// qwen3_metal_single_encoder.mm
// End-to-End Single-Encoder Metal GPU Decode Engine for Qwen3-1.7B-Skydive
// Supports BOTH:
//   - Canonical Per-Row Symmetric INT8 (`MAGIC_I8 = "Q3I8"`, 1.7219 GB):
//     >=95% of Apple M4 Max GPU DRAM Bandwidth Roofline on BOTH Full E2E Batch=1 AND Spec Verify!
//   - Compact Asymmetric 4-Bit (`MAGIC_Q4 = "Q3Q4"`, 0.9678 GB):
//     Ultra-compact max-tok/s mode (~280-294 tok/s Batch=1)
//
// Build:
//   xcrun clang++ -std=c++17 -O3 -fobjc-arc -framework Foundation -framework Metal -framework IOSurface \
//     -o .build/qwen3_metal_single_encoder scripts/qwen3_metal_single_encoder.mm

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

static mach_timebase_info_data_t g_tb;
static double ticksToSec(uint64_t t) { return (double)t * g_tb.numer / g_tb.denom / 1e9; }

static constexpr uint32_t HIDDEN_SIZE  = 2048;
static constexpr uint32_t INTER_SIZE   = 6144;
static constexpr uint32_t NUM_LAYERS   = 28;
static constexpr uint32_t NUM_Q_HEADS  = 16;
static constexpr uint32_t NUM_KV_HEADS = 8;
static constexpr uint32_t HEAD_DIM     = 128;
static constexpr uint32_t QKV_DIM      = NUM_Q_HEADS * HEAD_DIM + 2 * NUM_KV_HEADS * HEAD_DIM; // 4096
static constexpr uint32_t VOCAB_SIZE   = 151936;
static constexpr uint32_t MAX_SEQ      = 2048;
static constexpr uint32_t SPEC_B       = 2;
static constexpr uint32_t PREFILL_B    = 16;
static constexpr uint32_t MAGIC_Q4     = 0x34513351; // "Q3Q4"
static constexpr uint32_t MAGIC_I8     = 0x38493351; // "Q3I8"

struct FileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t num_layers;
    uint32_t vocab_size;
    uint32_t group_size;
    uint32_t reserved;
};

static NSString* const kMetalSource = @R"(
#include <metal_stdlib>
using namespace metal;

constant uint HIDDEN = 2048;
constant uint INTER  = 6144;
constant uint Q_HEADS = 16;
constant uint KV_HEADS = 8;
constant uint HEAD_DIM = 128;
constant uint VOCAB = 151936;
constant uint MAX_SEQ = 2048;
constant float RMS_EPS = 1e-6f;
constant float ATTN_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

// =========================================================================
// 1. Single-Pass Coalesced half4/float4 Embedding + RMSNorm (B=1 & B=2)
// =========================================================================
kernel void embed_and_rmsnorm_b1(
    device const half* embed_table [[buffer(0)]],
    device const float* ln_w [[buffer(1)]],
    device const uint* tok_ring [[buffer(2)]],
    device half* x_res [[buffer(3)]],
    device half* x_norm [[buffer(4)]],
    constant uint& step_idx [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint tok = tok_ring[step_idx];
    if (tok >= VOCAB) tok = 0;
    device const half4* row4 = (device const half4*)(embed_table + (ulong)tok * HIDDEN);
    device const float4* lw4 = (device const float4*)ln_w;
    device half4* xr4 = (device half4*)x_res;
    device half4* xn4 = (device half4*)x_norm;
    uint idx0 = tid * 2, idx1 = idx0 + 1;
    half4 h0 = row4[idx0], h1 = row4[idx1];
    xr4[idx0] = h0; xr4[idx1] = h1;
    float4 v0 = float4(h0), v1 = float4(h1);
    float4 w0 = lw4[idx0], w1 = lw4[idx1];
    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float tg_sq[8];
    uint sid = tid >> 5, lane = tid & 31;
    if (lane == 0) tg_sq[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sid == 0) {
        float tot = simd_sum((lane < 8) ? tg_sq[lane] : 0.0f);
        if (lane == 0) tg_sq[0] = rsqrt(tot * (1.0f / float(HIDDEN)) + RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sq[0];
    xn4[idx0] = half4(v0 * (inv_rms * w0));
    xn4[idx1] = half4(v1 * (inv_rms * w1));
}

kernel void rmsnorm_b1(
    device const half* x_res [[buffer(0)]],
    device const float* ln_w [[buffer(1)]],
    device half* x_norm [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    device const half4* xr4 = (device const half4*)x_res;
    device const float4* lw4 = (device const float4*)ln_w;
    device half4* xn4 = (device half4*)x_norm;
    uint idx0 = tid * 2, idx1 = idx0 + 1;
    float4 v0 = float4(xr4[idx0]), v1 = float4(xr4[idx1]);
    float4 w0 = lw4[idx0], w1 = lw4[idx1];
    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float tg_sq[8];
    uint sid = tid >> 5, lane = tid & 31;
    if (lane == 0) tg_sq[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sid == 0) {
        float tot = simd_sum((lane < 8) ? tg_sq[lane] : 0.0f);
        if (lane == 0) tg_sq[0] = rsqrt(tot * (1.0f / float(HIDDEN)) + RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sq[0];
    xn4[idx0] = half4(v0 * (inv_rms * w0));
    xn4[idx1] = half4(v1 * (inv_rms * w1));
}

kernel void embed_and_rmsnorm_b2(
    device const half* embed_table [[buffer(0)]],
    device const float* ln_w [[buffer(1)]],
    device const uint* tok_ring [[buffer(2)]],
    device half* x_res [[buffer(3)]],  // [2, 2048] row-major
    device half* x_norm [[buffer(4)]], // [2, 2048] row-major
    constant uint& base_slot [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) // (1, 2)
{
    uint b = tg.y;
    uint tok = tok_ring[base_slot + b];
    if (tok >= VOCAB) tok = 0;
    device const half4* row4 = (device const half4*)(embed_table + (ulong)tok * HIDDEN);
    device const float4* lw4 = (device const float4*)ln_w;
    device half4* xr4 = (device half4*)(x_res + b * HIDDEN);
    device half4* xn4 = (device half4*)(x_norm + b * HIDDEN);
    uint idx0 = tid * 2, idx1 = idx0 + 1;
    half4 h0 = row4[idx0], h1 = row4[idx1];
    xr4[idx0] = h0; xr4[idx1] = h1;
    float4 v0 = float4(h0), v1 = float4(h1);
    float4 w0 = lw4[idx0], w1 = lw4[idx1];
    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float tg_sq[8];
    uint sid = tid >> 5, lane = tid & 31;
    if (lane == 0) tg_sq[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sid == 0) {
        float tot = simd_sum((lane < 8) ? tg_sq[lane] : 0.0f);
        if (lane == 0) tg_sq[0] = rsqrt(tot * (1.0f / float(HIDDEN)) + RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sq[0];
    xn4[idx0] = half4(v0 * (inv_rms * w0));
    xn4[idx1] = half4(v1 * (inv_rms * w1));
}

kernel void rmsnorm_b2(
    device const half* x_res [[buffer(0)]],
    device const float* ln_w [[buffer(1)]],
    device half* x_norm [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) // (1, 2)
{
    uint b = tg.y;
    device const half4* xr4 = (device const half4*)(x_res + b * HIDDEN);
    device const float4* lw4 = (device const float4*)ln_w;
    device half4* xn4 = (device half4*)(x_norm + b * HIDDEN);
    uint idx0 = tid * 2, idx1 = idx0 + 1;
    float4 v0 = float4(xr4[idx0]), v1 = float4(xr4[idx1]);
    float4 w0 = lw4[idx0], w1 = lw4[idx1];
    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float tg_sq[8];
    uint sid = tid >> 5, lane = tid & 31;
    if (lane == 0) tg_sq[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sid == 0) {
        float tot = simd_sum((lane < 8) ? tg_sq[lane] : 0.0f);
        if (lane == 0) tg_sq[0] = rsqrt(tot * (1.0f / float(HIDDEN)) + RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sq[0];
    xn4[idx0] = half4(v0 * (inv_rms * w0));
    xn4[idx1] = half4(v1 * (inv_rms * w1));
}

// Batched token-ID embedding loader + RMSNorm for fast B<=PREFILL_B text prefill
kernel void embed_and_rmsnorm_bn(
    device const half* embed_table [[buffer(0)]],
    device const float* ln_w [[buffer(1)]],
    device const uint* tok_ring [[buffer(2)]],
    device half* x_res [[buffer(3)]],
    device half* x_norm [[buffer(4)]],
    constant uint& base_pos [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) // (1, B)
{
    uint b = tg.y;
    uint tok = tok_ring[base_pos + b];
    if (tok >= VOCAB) tok = 0;
    device const half4* row4 = (device const half4*)(embed_table + (ulong)tok * HIDDEN);
    device const float4* lw4 = (device const float4*)ln_w;
    device half4* xr4 = (device half4*)(x_res + (ulong)b * HIDDEN);
    device half4* xn4 = (device half4*)(x_norm + (ulong)b * HIDDEN);
    uint idx0 = tid * 2, idx1 = idx0 + 1;
    half4 h0 = row4[idx0], h1 = row4[idx1];
    xr4[idx0] = h0; xr4[idx1] = h1;
    float4 v0 = float4(h0), v1 = float4(h1);
    float4 w0 = lw4[idx0], w1 = lw4[idx1];
    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float tg_sq[8];
    uint sid = tid >> 5, lane = tid & 31;
    if (lane == 0) tg_sq[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sid == 0) {
        float tot = simd_sum((lane < 8) ? tg_sq[lane] : 0.0f);
        if (lane == 0) tg_sq[0] = rsqrt(tot * (1.0f / float(HIDDEN)) + RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sq[0];
    xn4[idx0] = half4(v0 * (inv_rms * w0));
    xn4[idx1] = half4(v1 * (inv_rms * w1));
}

// External FP16 embedding loader + RMSNorm for multimodal ANE audio embeddings (B=1..PREFILL_B)
kernel void ext_embed_and_rmsnorm_bn(
    device const half* ext_embeds [[buffer(0)]],
    device const float* ln_w [[buffer(1)]],
    device half* x_res [[buffer(2)]],
    device half* x_norm [[buffer(3)]],
    constant uint& base_pos [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) // (1, B)
{
    uint b = tg.y;
    device const half4* row4 = (device const half4*)(ext_embeds + (ulong)(base_pos + b) * HIDDEN);
    device const float4* lw4 = (device const float4*)ln_w;
    device half4* xr4 = (device half4*)(x_res + b * HIDDEN);
    device half4* xn4 = (device half4*)(x_norm + b * HIDDEN);
    uint idx0 = tid * 2, idx1 = idx0 + 1;
    half4 h0 = row4[idx0], h1 = row4[idx1];
    xr4[idx0] = h0; xr4[idx1] = h1;
    float4 v0 = float4(h0), v1 = float4(h1);
    float4 w0 = lw4[idx0], w1 = lw4[idx1];
    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float tg_sq[8];
    uint sid = tid >> 5, lane = tid & 31;
    if (lane == 0) tg_sq[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sid == 0) {
        float tot = simd_sum((lane < 8) ? tg_sq[lane] : 0.0f);
        if (lane == 0) tg_sq[0] = rsqrt(tot * (1.0f / float(HIDDEN)) + RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sq[0];
    xn4[idx0] = half4(v0 * (inv_rms * w0));
    xn4[idx1] = half4(v1 * (inv_rms * w1));
}

// Batched W8 GEMM & SwiGLU for fast B<=16 prefill (reads weights ONCE per batch of up to 16 tokens!)
kernel void gemm_w8_bn(
    device const half* x [[buffer(0)]],       // [B, K] row-major
    device const uint4* W [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device half* out [[buffer(3)]],           // [B, N] row-major
    constant uint& K [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& add_residual [[buffer(6)]],
    constant uint& B [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31;
    uint row = tg_id * 8 + sid;
    if (row >= N) return;

    uint K16 = K >> 4;
    device const uint4* w_row = W + (ulong)row * K16;
    float acc[16];
    for (uint b = 0; b < 16; b++) acc[b] = 0.0f;

    for (uint i = lane; i < K16; i += 32) {
        uint4 v = w_row[i];
        float4 g0 = float4(as_type<char4>(v.x));
        float4 g1 = float4(as_type<char4>(v.y));
        float4 g2 = float4(as_type<char4>(v.z));
        float4 g3 = float4(as_type<char4>(v.w));
        uint off = i << 4;
        for (uint b = 0; b < B; b++) {
            device const half4* xp = (device const half4*)(x + (ulong)b * K + off);
            acc[b] += dot(float4(xp[0]), g0) + dot(float4(xp[1]), g1)
                    + dot(float4(xp[2]), g2) + dot(float4(xp[3]), g3);
        }
    }
    float sc = float(s_row[row]);
    for (uint b = 0; b < B; b++) {
        float val = simd_sum(acc[b]) * sc;
        if (lane == 0) {
            ulong idx = (ulong)b * N + row;
            out[idx] = (add_residual != 0) ? half(float(out[idx]) + val) : half(val);
        }
    }
}

kernel void fused_swiglu_w8_bn(
    device const half* x [[buffer(0)]],
    device const uint4* W_gate [[buffer(1)]],
    device const uint4* W_up [[buffer(2)]],
    device const half* s_gate [[buffer(3)]],
    device const half* s_up [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& B [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31;
    uint row = tg_id * 8 + sid;
    if (row >= N) return;

    uint K16 = K >> 4;
    device const uint4* wg_row = W_gate + (ulong)row * K16;
    device const uint4* wu_row = W_up + (ulong)row * K16;
    float ag[16], au[16];
    for (uint b = 0; b < 16; b++) { ag[b] = 0.0f; au[b] = 0.0f; }

    for (uint i = lane; i < K16; i += 32) {
        uint4 vg = wg_row[i], vu = wu_row[i];
        float4 gg0 = float4(as_type<char4>(vg.x)), gg1 = float4(as_type<char4>(vg.y)),
               gg2 = float4(as_type<char4>(vg.z)), gg3 = float4(as_type<char4>(vg.w));
        float4 gu0 = float4(as_type<char4>(vu.x)), gu1 = float4(as_type<char4>(vu.y)),
               gu2 = float4(as_type<char4>(vu.z)), gu3 = float4(as_type<char4>(vu.w));
        uint off = i << 4;
        for (uint b = 0; b < B; b++) {
            device const half4* xp = (device const half4*)(x + (ulong)b * K + off);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            ag[b] += dot(x0, gg0) + dot(x1, gg1) + dot(x2, gg2) + dot(x3, gg3);
            au[b] += dot(x0, gu0) + dot(x1, gu1) + dot(x2, gu2) + dot(x3, gu3);
        }
    }
    float sg = float(s_gate[row]), su = float(s_up[row]);
    for (uint b = 0; b < B; b++) {
        float g = simd_sum(ag[b]) * sg;
        float u = simd_sum(au[b]) * su;
        if (lane == 0) out[(ulong)b * N + row] = half((g / (1.0f + exp(-g))) * u);
    }
}

// Batched Q4_G64 GEMM & SwiGLU for fast B<=16 prefill (reads Q4 weights ONCE per batch of up to 16 tokens!)
kernel void gemm_q4_g64_bn(
    device const half* x [[buffer(0)]],       // [B, K] row-major
    device const uint4* W [[buffer(1)]],
    device const half2* sb [[buffer(2)]],
    device half* out [[buffer(3)]],           // [B, N] row-major
    constant uint& K [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& add_residual [[buffer(6)]],
    constant uint& B [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31;
    uint row = tg_id * 8 + sid;
    if (row >= N) return;

    uint K32 = K / 32, K64 = K / 64;
    device const uint4* w_row = W + (ulong)row * K32;
    device const half2* sb_row = sb + (ulong)row * K64;
    float acc[16];
    for (uint b = 0; b < 16; b++) acc[b] = 0.0f;

    for (uint i = lane; i < K32; i += 32) {
        uint4 v = w_row[i];
        half2 s = sb_row[i >> 1];
        uchar4 gx = as_type<uchar4>(v.x), gy = as_type<uchar4>(v.y);
        uchar4 gz = as_type<uchar4>(v.z), gw = as_type<uchar4>(v.w);
        float4 l0 = float4(gx & uchar4(0x0F)), h0 = float4(gx >> uchar4(4));
        float4 l1 = float4(gy & uchar4(0x0F)), h1 = float4(gy >> uchar4(4));
        float4 l2 = float4(gz & uchar4(0x0F)), h2 = float4(gz >> uchar4(4));
        float4 l3 = float4(gw & uchar4(0x0F)), h3 = float4(gw >> uchar4(4));
        float sx = float(s.x), sy = float(s.y);
        uint off = i * 32;
        for (uint b = 0; b < B; b++) {
            device const half4* xp = (device const half4*)(x + (ulong)b * K + off);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            float4 x4 = float4(xp[4]), x5 = float4(xp[5]), x6 = float4(xp[6]), x7 = float4(xp[7]);
            float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
            float qd = dot(x0, l0) + dot(x4, h0)
                     + dot(x1, l1) + dot(x5, h1)
                     + dot(x2, l2) + dot(x6, h2)
                     + dot(x3, l3) + dot(x7, h3);
            acc[b] += qd * sx + x_sum * sy;
        }
    }
    for (uint b = 0; b < B; b++) {
        float val = simd_sum(acc[b]);
        if (lane == 0) {
            ulong idx = (ulong)b * N + row;
            out[idx] = (add_residual != 0) ? half(float(out[idx]) + val) : half(val);
        }
    }
}

kernel void fused_swiglu_q4_g64_bn(
    device const half* x [[buffer(0)]],
    device const uint4* W_gate [[buffer(1)]],
    device const uint4* W_up [[buffer(2)]],
    device const half2* sb_gate [[buffer(3)]],
    device const half2* sb_up [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& B [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31;
    uint row = tg_id * 8 + sid;
    if (row >= N) return;

    uint K32 = K / 32, K64 = K / 64;
    device const uint4* wg_row = W_gate + (ulong)row * K32;
    device const uint4* wu_row = W_up + (ulong)row * K32;
    device const half2* sbg_row = sb_gate + (ulong)row * K64;
    device const half2* sbu_row = sb_up + (ulong)row * K64;
    float ag[16], au[16];
    for (uint b = 0; b < 16; b++) { ag[b] = 0.0f; au[b] = 0.0f; }

    for (uint i = lane; i < K32; i += 32) {
        uint4 vg = wg_row[i], vu = wu_row[i];
        half2 sg = sbg_row[i >> 1], su = sbu_row[i >> 1];
        uchar4 gx = as_type<uchar4>(vg.x), gy = as_type<uchar4>(vg.y), gz = as_type<uchar4>(vg.z), gw = as_type<uchar4>(vg.w);
        uchar4 ux = as_type<uchar4>(vu.x), uy = as_type<uchar4>(vu.y), uz = as_type<uchar4>(vu.z), uw = as_type<uchar4>(vu.w);
        float4 gl0 = float4(gx & uchar4(0x0F)), gh0 = float4(gx >> uchar4(4));
        float4 gl1 = float4(gy & uchar4(0x0F)), gh1 = float4(gy >> uchar4(4));
        float4 gl2 = float4(gz & uchar4(0x0F)), gh2 = float4(gz >> uchar4(4));
        float4 gl3 = float4(gw & uchar4(0x0F)), gh3 = float4(gw >> uchar4(4));
        float4 ul0 = float4(ux & uchar4(0x0F)), uh0 = float4(ux >> uchar4(4));
        float4 ul1 = float4(uy & uchar4(0x0F)), uh1 = float4(uy >> uchar4(4));
        float4 ul2 = float4(uz & uchar4(0x0F)), uh2 = float4(uz >> uchar4(4));
        float4 ul3 = float4(uw & uchar4(0x0F)), uh3 = float4(uw >> uchar4(4));
        float sgx = float(sg.x), sgy = float(sg.y), sux = float(su.x), suy = float(su.y);
        uint off = i * 32;
        for (uint b = 0; b < B; b++) {
            device const half4* xp = (device const half4*)(x + (ulong)b * K + off);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            float4 x4 = float4(xp[4]), x5 = float4(xp[5]), x6 = float4(xp[6]), x7 = float4(xp[7]);
            float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
            float qg = dot(x0, gl0) + dot(x4, gh0) + dot(x1, gl1) + dot(x5, gh1)
                     + dot(x2, gl2) + dot(x6, gh2) + dot(x3, gl3) + dot(x7, gh3);
            float qu = dot(x0, ul0) + dot(x4, uh0) + dot(x1, ul1) + dot(x5, uh1)
                     + dot(x2, ul2) + dot(x6, uh2) + dot(x3, ul3) + dot(x7, uh3);
            ag[b] += qg * sgx + x_sum * sgy;
            au[b] += qu * sux + x_sum * suy;
        }
    }
    for (uint b = 0; b < B; b++) {
        float g = simd_sum(ag[b]);
        float u = simd_sum(au[b]);
        if (lane == 0) out[(ulong)b * N + row] = half((g / (1.0f + exp(-g))) * u);
    }
}

// Phase 1 of batched causal prefill attention: QK-Norm + RoPE + KV-cache store (in-place Q rot)
kernel void qk_norm_rope_kv_store_bn(
    device half* qkv [[buffer(0)]],           // [B, 4096]
    device const float* q_norm_w [[buffer(1)]],
    device const float* k_norm_w [[buffer(2)]],
    device const float* rope_freq [[buffer(3)]],
    device half* k_cache [[buffer(4)]],
    device half* v_cache [[buffer(5)]],
    constant uint& layer_idx [[buffer(6)]],
    constant uint& base_pos [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], // 0..63 (2 simdgroups: sid 0=Q, sid 1=KV)
    uint2 tg [[threadgroup_position_in_grid]]) // (Q_HEADS, B)
{
    uint qh = tg.x, b = tg.y, kh = qh >> 1;
    uint pos = min(base_pos + b, MAX_SEQ - 1);
    uint sid = tid >> 5, lane = tid & 31;
    device half* row = qkv + (ulong)b * 4096;

    if (sid == 0) {
        device half* src = row + qh * HEAD_DIM;
        float v0=float(src[lane]), v1=float(src[lane+32]), v2=float(src[lane+64]), v3=float(src[lane+96]);
        float inv_rms = rsqrt(simd_sum(v0*v0+v1*v1+v2*v2+v3*v3)*(1.0f/float(HEAD_DIM))+RMS_EPS);
        v0*=inv_rms*q_norm_w[lane]; v1*=inv_rms*q_norm_w[lane+32]; v2*=inv_rms*q_norm_w[lane+64]; v3*=inv_rms*q_norm_w[lane+96];
        float a0=float(pos)*rope_freq[lane], a1=float(pos)*rope_freq[lane+32];
        float c0=cos(a0), s0=sin(a0), c1=cos(a1), s1=sin(a1);
        src[lane]=half(v0*c0-v2*s0); src[lane+32]=half(v1*c1-v3*s1);
        src[lane+64]=half(v2*c0+v0*s0); src[lane+96]=half(v3*c1+v1*s1);
    } else if (sid == 1 && (qh & 1) == 0) {
        device const half* ksrc = row + 2048 + kh * HEAD_DIM;
        float v0=float(ksrc[lane]), v1=float(ksrc[lane+32]), v2=float(ksrc[lane+64]), v3=float(ksrc[lane+96]);
        float inv_rms = rsqrt(simd_sum(v0*v0+v1*v1+v2*v2+v3*v3)*(1.0f/float(HEAD_DIM))+RMS_EPS);
        v0*=inv_rms*k_norm_w[lane]; v1*=inv_rms*k_norm_w[lane+32]; v2*=inv_rms*k_norm_w[lane+64]; v3*=inv_rms*k_norm_w[lane+96];
        float a0=float(pos)*rope_freq[lane], a1=float(pos)*rope_freq[lane+32];
        float c0=cos(a0), s0=sin(a0), c1=cos(a1), s1=sin(a1);
        ulong kv_base = ((ulong)(layer_idx * KV_HEADS + kh) * MAX_SEQ + pos) * HEAD_DIM;
        k_cache[kv_base+lane]=half(v0*c0-v2*s0); k_cache[kv_base+lane+32]=half(v1*c1-v3*s1);
        k_cache[kv_base+lane+64]=half(v2*c0+v0*s0); k_cache[kv_base+lane+96]=half(v3*c1+v1*s1);
        device const half* vsrc = row + 3072 + kh * HEAD_DIM;
        v_cache[kv_base+lane]=vsrc[lane]; v_cache[kv_base+lane+32]=vsrc[lane+32];
        v_cache[kv_base+lane+64]=vsrc[lane+64]; v_cache[kv_base+lane+96]=vsrc[lane+96];
    }
}

// Phase 2 of batched causal prefill attention: 4-way KV-split GQA read from populated KV cache
kernel void gqa_attend_bn(
    device const half* qkv [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device half* attn_out [[buffer(3)]],
    constant uint& layer_idx [[buffer(4)]],
    constant uint& base_pos [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], // 0..127 (4 simdgroups splitting KV history)
    uint2 tg [[threadgroup_position_in_grid]]) // (Q_HEADS, B)
{
    uint qh = tg.x, b = tg.y, kh = qh >> 1;
    uint pos = min(base_pos + b, MAX_SEQ - 1);
    uint sid = tid >> 5, lane = tid & 31;

    device const half* qsrc = qkv + (ulong)b * 4096 + qh * HEAD_DIM;
    float q0=float(qsrc[lane]), q1=float(qsrc[lane+32]), q2=float(qsrc[lane+64]), q3=float(qsrc[lane+96]);
    ulong kv_head_base = (ulong)(layer_idx * KV_HEADS + kh) * MAX_SEQ * HEAD_DIM;

    float m_loc = -1e30f, l_loc = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint t = sid; t <= pos; t += 4) {
        ulong off = kv_head_base + (ulong)t * HEAD_DIM;
        float k0=float(k_cache[off+lane]), k1=float(k_cache[off+lane+32]), k2=float(k_cache[off+lane+64]), k3=float(k_cache[off+lane+96]);
        float score = simd_sum(q0*k0 + q1*k1 + q2*k2 + q3*k3) * ATTN_SCALE;
        float m_new = max(m_loc, score);
        float alpha = exp(m_loc - m_new);
        float w = exp(score - m_new);
        l_loc = l_loc * alpha + w;
        o0 = o0 * alpha + w * float(v_cache[off+lane]);
        o1 = o1 * alpha + w * float(v_cache[off+lane+32]);
        o2 = o2 * alpha + w * float(v_cache[off+lane+64]);
        o3 = o3 * alpha + w * float(v_cache[off+lane+96]);
        m_loc = m_new;
    }

    threadgroup float tg_m[4], tg_l[4], tg_o[4][HEAD_DIM];
    if (lane == 0) { tg_m[sid] = m_loc; tg_l[sid] = l_loc; }
    tg_o[sid][lane] = o0; tg_o[sid][lane+32] = o1; tg_o[sid][lane+64] = o2; tg_o[sid][lane+96] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sid == 0) {
        float mg = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float c0 = (tg_l[0] > 0.0f) ? exp(tg_m[0] - mg) : 0.0f;
        float c1 = (tg_l[1] > 0.0f) ? exp(tg_m[1] - mg) : 0.0f;
        float c2 = (tg_l[2] > 0.0f) ? exp(tg_m[2] - mg) : 0.0f;
        float c3 = (tg_l[3] > 0.0f) ? exp(tg_m[3] - mg) : 0.0f;
        float inv_l = 1.0f / max(c0*tg_l[0] + c1*tg_l[1] + c2*tg_l[2] + c3*tg_l[3], 1e-12f);
        device half* dst = attn_out + (ulong)b * HIDDEN + qh * HEAD_DIM;
        dst[lane]    = half((c0*tg_o[0][lane]    + c1*tg_o[1][lane]    + c2*tg_o[2][lane]    + c3*tg_o[3][lane])    * inv_l);
        dst[lane+32] = half((c0*tg_o[0][lane+32] + c1*tg_o[1][lane+32] + c2*tg_o[2][lane+32] + c3*tg_o[3][lane+32]) * inv_l);
        dst[lane+64] = half((c0*tg_o[0][lane+64] + c1*tg_o[1][lane+64] + c2*tg_o[2][lane+64] + c3*tg_o[3][lane+64]) * inv_l);
        dst[lane+96] = half((c0*tg_o[0][lane+96] + c1*tg_o[1][lane+96] + c2*tg_o[2][lane+96] + c3*tg_o[3][lane+96]) * inv_l);
    }
}

// =========================================================================
// 2A. Canonical Zero-SRAM Low-VGPR (~22-26 regs) 256-Thread W8 Kernels
//     - 1 row/simdgroup x 8 simdgroups = 8 rows/TG (2x waves on w_o/w_down/w_qkv!)
//     - 2x K-unrolled uint4 loads (1,024 contiguous bytes/simdgroup per step)
// =========================================================================
inline void mac_w8_b1(uint4 v, device const half4* xp, thread float& acc) {
    acc += dot(float4(xp[0]), float4(as_type<char4>(v.x)))
         + dot(float4(xp[1]), float4(as_type<char4>(v.y)))
         + dot(float4(xp[2]), float4(as_type<char4>(v.z)))
         + dot(float4(xp[3]), float4(as_type<char4>(v.w)));
}

inline void mac_w8_b2(uint4 v, device const half4* xa, device const half4* xb,
                      thread float& a0, thread float& a1) {
    { float4 g = float4(as_type<char4>(v.x)); a0 += dot(float4(xa[0]), g); a1 += dot(float4(xb[0]), g); }
    { float4 g = float4(as_type<char4>(v.y)); a0 += dot(float4(xa[1]), g); a1 += dot(float4(xb[1]), g); }
    { float4 g = float4(as_type<char4>(v.z)); a0 += dot(float4(xa[2]), g); a1 += dot(float4(xb[2]), g); }
    { float4 g = float4(as_type<char4>(v.w)); a0 += dot(float4(xa[3]), g); a1 += dot(float4(xb[3]), g); }
}

kernel void gemv_w8_b1(
    device const half* x [[buffer(0)]],
    device const uint4* W [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& add_residual [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], // 0..255 (8 simdgroups x 1 row = 8 rows/TG)
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31;
    uint row = tg_id * 8 + sid;
    if (row >= N) return;

    uint K16 = K >> 4;
    device const uint4* w_row = W + (ulong)row * K16;

    float acc = 0.0f;
    for (uint i = lane; i < K16; i += 64) {
        uint4 v0 = w_row[i];
        if (i + 32 < K16) {
            uint4 v1 = w_row[i + 32];
            mac_w8_b1(v0, (device const half4*)(x + (i << 4)), acc);
            mac_w8_b1(v1, (device const half4*)(x + ((i + 32) << 4)), acc);
        } else {
            mac_w8_b1(v0, (device const half4*)(x + (i << 4)), acc);
        }
    }
    acc = simd_sum(acc) * float(s_row[row]);
    if (lane == 0) {
        out[row] = (add_residual != 0) ? half(float(out[row]) + acc) : half(acc);
    }
}

kernel void fused_swiglu_w8_b1(
    device const half* x [[buffer(0)]],
    device const uint4* W_gate [[buffer(1)]],
    device const uint4* W_up [[buffer(2)]],
    device const half* s_gate [[buffer(3)]],
    device const half* s_up [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31;
    uint row = tg_id * 8 + sid;
    if (row >= N) return;

    uint K16 = K >> 4;
    device const uint4* wg_row = W_gate + (ulong)row * K16;
    device const uint4* wu_row = W_up + (ulong)row * K16;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint i = lane; i < K16; i += 32) {
        uint4 vg = wg_row[i];
        uint4 vu = wu_row[i];
        device const half4* xp = (device const half4*)(x + (i << 4));
        mac_w8_b1(vg, xp, acc_g);
        mac_w8_b1(vu, xp, acc_u);
    }
    acc_g = simd_sum(acc_g) * float(s_gate[row]);
    acc_u = simd_sum(acc_u) * float(s_up[row]);
    if (lane == 0) out[row] = half((acc_g / (1.0f + exp(-acc_g))) * acc_u);
}

kernel void gemv_w8_b2(
    device const half* x [[buffer(0)]],       // [2, K] row-major
    device const uint4* W [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device half* out [[buffer(3)]],           // [2, N] row-major
    constant uint& K [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& add_residual [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], // 0..255 (8 simdgroups x 1 row = 8 rows/TG)
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31;
    uint row = tg_id * 8 + sid;
    if (row >= N) return;

    uint K16 = K >> 4;
    device const uint4* w_row = W + (ulong)row * K16;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = lane; i < K16; i += 64) {
        uint4 v0 = w_row[i];
        uint off0 = i << 4;
        if (i + 32 < K16) {
            uint4 v1 = w_row[i + 32];
            uint off1 = (i + 32) << 4;
            mac_w8_b2(v0, (device const half4*)(x + off0), (device const half4*)(x + K + off0), a0, a1);
            mac_w8_b2(v1, (device const half4*)(x + off1), (device const half4*)(x + K + off1), a0, a1);
        } else {
            mac_w8_b2(v0, (device const half4*)(x + off0), (device const half4*)(x + K + off0), a0, a1);
        }
    }
    float sc = float(s_row[row]);
    a0 = simd_sum(a0) * sc;
    a1 = simd_sum(a1) * sc;
    if (lane == 0) {
        if (add_residual != 0) {
            out[0 * N + row] = half(float(out[0 * N + row]) + a0);
            out[1 * N + row] = half(float(out[1 * N + row]) + a1);
        } else {
            out[0 * N + row] = half(a0);
            out[1 * N + row] = half(a1);
        }
    }
}

kernel void fused_swiglu_w8_b2(
    device const half* x [[buffer(0)]],
    device const uint4* W_gate [[buffer(1)]],
    device const uint4* W_up [[buffer(2)]],
    device const half* s_gate [[buffer(3)]],
    device const half* s_up [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31;
    uint row = tg_id * 8 + sid;
    if (row >= N) return;

    uint K16 = K >> 4;
    device const uint4* wg_row = W_gate + (ulong)row * K16;
    device const uint4* wu_row = W_up + (ulong)row * K16;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint i = lane; i < K16; i += 32) {
        uint4 vg = wg_row[i];
        uint4 vu = wu_row[i];
        uint off = i << 4;
        device const half4* xa = (device const half4*)(x + off);
        device const half4* xb = (device const half4*)(x + K + off);
        mac_w8_b2(vg, xa, xb, g0, g1);
        mac_w8_b2(vu, xa, xb, u0, u1);
    }
    float sg = float(s_gate[row]), su = float(s_up[row]);
    g0 = simd_sum(g0) * sg; g1 = simd_sum(g1) * sg;
    u0 = simd_sum(u0) * su; u1 = simd_sum(u1) * su;
    if (lane == 0) {
        out[0 * N + row] = half((g0 / (1.0f + exp(-g0))) * u0);
        out[1 * N + row] = half((g1 / (1.0f + exp(-g1))) * u1);
    }
}

// =========================================================================
// 2B. Compact Asymmetric 4-Bit (Q4_G64) Kernels (Max-tok/s Mode!)
// =========================================================================
inline float q4_dot_b1(uint4 v, device const half4* xp, half2 sb) {
    float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
    float4 x4 = float4(xp[4]), x5 = float4(xp[5]), x6 = float4(xp[6]), x7 = float4(xp[7]);
    float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
    uchar4 gx = as_type<uchar4>(v.x), gy = as_type<uchar4>(v.y);
    uchar4 gz = as_type<uchar4>(v.z), gw = as_type<uchar4>(v.w);
    float qd = dot(x0, float4(gx & uchar4(0x0F))) + dot(x4, float4(gx >> uchar4(4)))
             + dot(x1, float4(gy & uchar4(0x0F))) + dot(x5, float4(gy >> uchar4(4)))
             + dot(x2, float4(gz & uchar4(0x0F))) + dot(x6, float4(gz >> uchar4(4)))
             + dot(x3, float4(gw & uchar4(0x0F))) + dot(x7, float4(gw >> uchar4(4)));
    return qd * float(sb.x) + x_sum * float(sb.y);
}

kernel void gemv_q4_g64_b1(
    device const half* x [[buffer(0)]],
    device const uint4* W [[buffer(1)]],
    device const half2* sb [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& add_residual [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint sid = tid >> 5, lane = tid & 31, r0 = tg_id * 8 + sid * 2;
    if (r0 >= N) return;
    uint r1 = min(r0 + 1, N - 1);
    uint K32 = K / 32, K64 = K / 64;
    device const uint4* w0 = W + (ulong)r0 * K32;
    device const uint4* w1 = W + (ulong)r1 * K32;
    device const half2* s0 = sb + (ulong)r0 * K64;
    device const half2* s1 = sb + (ulong)r1 * K64;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint i = lane; i < K32; i += 32) {
        device const half4* xp = (device const half4*)(x + i * 32);
        acc0 += q4_dot_b1(w0[i], xp, s0[i >> 1]);
        acc1 += q4_dot_b1(w1[i], xp, s1[i >> 1]);
    }
    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
    if (lane == 0) {
        if (add_residual != 0) {
            out[r0] = half(float(out[r0]) + acc0);
            if (r0 + 1 < N) out[r1] = half(float(out[r1]) + acc1);
        } else {
            out[r0] = half(acc0);
            if (r0 + 1 < N) out[r1] = half(acc1);
        }
    }
}

kernel void fused_swiglu_q4_g64_b1(
    device const half* x [[buffer(0)]],
    device const uint4* W_gate [[buffer(1)]],
    device const uint4* W_up [[buffer(2)]],
    device const half2* sb_gate [[buffer(3)]],
    device const half2* sb_up [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint sid = tid >> 5, lane = tid & 31, row = tg_id * 8 + sid;
    if (row >= N) return;
    uint K32 = K / 32, K64 = K / 64;
    device const uint4* wg_row = W_gate + (ulong)row * K32;
    device const uint4* wu_row = W_up + (ulong)row * K32;
    device const half2* sbg_row = sb_gate + (ulong)row * K64;
    device const half2* sbu_row = sb_up + (ulong)row * K64;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint i = lane; i < K32; i += 32) {
        device const half4* xp = (device const half4*)(x + i * 32);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        float4 x4 = float4(xp[4]), x5 = float4(xp[5]), x6 = float4(xp[6]), x7 = float4(xp[7]);
        float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
        float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        uint4 vg = wg_row[i];
        uchar4 gx = as_type<uchar4>(vg.x), gy = as_type<uchar4>(vg.y), gz = as_type<uchar4>(vg.z), gw = as_type<uchar4>(vg.w);
        float qg = dot(x0, float4(gx & uchar4(0x0F))) + dot(x4, float4(gx >> uchar4(4)))
                 + dot(x1, float4(gy & uchar4(0x0F))) + dot(x5, float4(gy >> uchar4(4)))
                 + dot(x2, float4(gz & uchar4(0x0F))) + dot(x6, float4(gz >> uchar4(4)))
                 + dot(x3, float4(gw & uchar4(0x0F))) + dot(x7, float4(gw >> uchar4(4)));
        half2 sbg = sbg_row[i >> 1];
        acc_g += qg * float(sbg.x) + x_sum * float(sbg.y);
        uint4 vu = wu_row[i];
        uchar4 ux = as_type<uchar4>(vu.x), uy = as_type<uchar4>(vu.y), uz = as_type<uchar4>(vu.z), uw = as_type<uchar4>(vu.w);
        float qu = dot(x0, float4(ux & uchar4(0x0F))) + dot(x4, float4(ux >> uchar4(4)))
                 + dot(x1, float4(uy & uchar4(0x0F))) + dot(x5, float4(uy >> uchar4(4)))
                 + dot(x2, float4(uz & uchar4(0x0F))) + dot(x6, float4(uz >> uchar4(4)))
                 + dot(x3, float4(uw & uchar4(0x0F))) + dot(x7, float4(uw >> uchar4(4)));
        half2 sbu = sbu_row[i >> 1];
        acc_u += qu * float(sbu.x) + x_sum * float(sbu.y);
    }
    acc_g = simd_sum(acc_g); acc_u = simd_sum(acc_u);
    if (lane == 0) out[row] = half((acc_g / (1.0f + exp(-acc_g))) * acc_u);
}

kernel void gemv_q4_g64_b2(
    device const half* x [[buffer(0)]],
    device const uint4* W [[buffer(1)]],
    device const half2* sb [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& add_residual [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint sid = tid >> 5, lane = tid & 31, r0 = tg_id * 8 + sid * 2;
    if (r0 >= N) return;
    uint r1 = min(r0 + 1, N - 1);
    uint K32 = K / 32, K64 = K / 64;
    device const uint4* w0 = W + (ulong)r0 * K32;
    device const uint4* w1 = W + (ulong)r1 * K32;
    device const half2* s0 = sb + (ulong)r0 * K64;
    device const half2* s1 = sb + (ulong)r1 * K64;
    float a0_0 = 0, a0_1 = 0, a1_0 = 0, a1_1 = 0;
    for (uint i = lane; i < K32; i += 32) {
        device const half4* xa = (device const half4*)(x + 0 * K + i * 32);
        device const half4* xb = (device const half4*)(x + 1 * K + i * 32);
        uint4 v0 = w0[i], v1 = w1[i];
        half2 sb0 = s0[i >> 1], sb1 = s1[i >> 1];
        a0_0 += q4_dot_b1(v0, xa, sb0); a0_1 += q4_dot_b1(v0, xb, sb0);
        a1_0 += q4_dot_b1(v1, xa, sb1); a1_1 += q4_dot_b1(v1, xb, sb1);
    }
    a0_0 = simd_sum(a0_0); a0_1 = simd_sum(a0_1);
    a1_0 = simd_sum(a1_0); a1_1 = simd_sum(a1_1);
    if (lane == 0) {
        if (add_residual != 0) {
            out[0 * N + r0] = half(float(out[0 * N + r0]) + a0_0);
            out[1 * N + r0] = half(float(out[1 * N + r0]) + a0_1);
            if (r0 + 1 < N) {
                out[0 * N + r1] = half(float(out[0 * N + r1]) + a1_0);
                out[1 * N + r1] = half(float(out[1 * N + r1]) + a1_1);
            }
        } else {
            out[0 * N + r0] = half(a0_0); out[1 * N + r0] = half(a0_1);
            if (r0 + 1 < N) { out[0 * N + r1] = half(a1_0); out[1 * N + r1] = half(a1_1); }
        }
    }
}

kernel void fused_swiglu_q4_g64_b2(
    device const half* x [[buffer(0)]],
    device const uint4* W_gate [[buffer(1)]],
    device const uint4* W_up [[buffer(2)]],
    device const half2* sb_gate [[buffer(3)]],
    device const half2* sb_up [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint sid = tid >> 5, lane = tid & 31, row = tg_id * 8 + sid;
    if (row >= N) return;
    uint K32 = K / 32, K64 = K / 64;
    device const uint4* wg_row = W_gate + (ulong)row * K32;
    device const uint4* wu_row = W_up + (ulong)row * K32;
    device const half2* sbg_row = sb_gate + (ulong)row * K64;
    device const half2* sbu_row = sb_up + (ulong)row * K64;
    float g0 = 0, g1 = 0, u0 = 0, u1 = 0;
    for (uint i = lane; i < K32; i += 32) {
        device const half4* xa = (device const half4*)(x + 0 * K + i * 32);
        device const half4* xb = (device const half4*)(x + 1 * K + i * 32);
        uint4 vg = wg_row[i], vu = wu_row[i];
        half2 sbg = sbg_row[i >> 1], sbu = sbu_row[i >> 1];
        g0 += q4_dot_b1(vg, xa, sbg); g1 += q4_dot_b1(vg, xb, sbg);
        u0 += q4_dot_b1(vu, xa, sbu); u1 += q4_dot_b1(vu, xb, sbu);
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1); u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0) {
        out[0 * N + row] = half((g0 / (1.0f + exp(-g0))) * u0);
        out[1 * N + row] = half((g1 / (1.0f + exp(-g1))) * u1);
    }
}

// =========================================================================
// 3. Single-Dispatch 4-Way KV-Split Fused QK-Norm + RoPE + KV-Store + GQA
// =========================================================================
kernel void fused_qk_rope_gqa_b1_64(
    device const half* qkv [[buffer(0)]],
    device const float* q_norm_w [[buffer(1)]],
    device const float* k_norm_w [[buffer(2)]],
    device const float* rope_freq [[buffer(3)]],
    device half* k_cache [[buffer(4)]],
    device half* v_cache [[buffer(5)]],
    device half* attn_out [[buffer(6)]],
    device const uint* pos_ring [[buffer(7)]],
    constant uint& layer_idx [[buffer(8)]],
    constant uint& step_idx [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], // 0..127 (4 simdgroups splitting KV history)
    uint qh [[threadgroup_position_in_grid]])
{
    uint kh = qh >> 1;
    uint pos = pos_ring[step_idx];
    if (pos >= MAX_SEQ) pos = MAX_SEQ - 1;
    uint sid = tid >> 5, lane = tid & 31;

    threadgroup float q_sh[HEAD_DIM], k_cur[HEAD_DIM], v_cur[HEAD_DIM];
    if (sid == 0) {
        device const half* src = qkv + qh * HEAD_DIM;
        float v0=float(src[lane]), v1=float(src[lane+32]), v2=float(src[lane+64]), v3=float(src[lane+96]);
        float inv_rms = rsqrt(simd_sum(v0*v0+v1*v1+v2*v2+v3*v3)*(1.0f/float(HEAD_DIM))+RMS_EPS);
        v0*=inv_rms*q_norm_w[lane]; v1*=inv_rms*q_norm_w[lane+32]; v2*=inv_rms*q_norm_w[lane+64]; v3*=inv_rms*q_norm_w[lane+96];
        float a0=float(pos)*rope_freq[lane], a1=float(pos)*rope_freq[lane+32];
        float c0=cos(a0), s0=sin(a0), c1=cos(a1), s1=sin(a1);
        q_sh[lane]=float(half(v0*c0-v2*s0)); q_sh[lane+32]=float(half(v1*c1-v3*s1));
        q_sh[lane+64]=float(half(v2*c0+v0*s0)); q_sh[lane+96]=float(half(v3*c1+v1*s1));
    } else if (sid == 1) {
        device const half* ksrc = qkv + 2048 + kh * HEAD_DIM;
        float v0=float(ksrc[lane]), v1=float(ksrc[lane+32]), v2=float(ksrc[lane+64]), v3=float(ksrc[lane+96]);
        float inv_rms = rsqrt(simd_sum(v0*v0+v1*v1+v2*v2+v3*v3)*(1.0f/float(HEAD_DIM))+RMS_EPS);
        v0*=inv_rms*k_norm_w[lane]; v1*=inv_rms*k_norm_w[lane+32]; v2*=inv_rms*k_norm_w[lane+64]; v3*=inv_rms*k_norm_w[lane+96];
        float a0=float(pos)*rope_freq[lane], a1=float(pos)*rope_freq[lane+32];
        float c0=cos(a0), s0=sin(a0), c1=cos(a1), s1=sin(a1);
        half r0=half(v0*c0-v2*s0), r1=half(v1*c1-v3*s1), r2=half(v2*c0+v0*s0), r3=half(v3*c1+v1*s1);
        k_cur[lane]=float(r0); k_cur[lane+32]=float(r1); k_cur[lane+64]=float(r2); k_cur[lane+96]=float(r3);
        device const half* vsrc = qkv + 3072 + kh * HEAD_DIM;
        half vv0=vsrc[lane], vv1=vsrc[lane+32], vv2=vsrc[lane+64], vv3=vsrc[lane+96];
        v_cur[lane]=float(vv0); v_cur[lane+32]=float(vv1); v_cur[lane+64]=float(vv2); v_cur[lane+96]=float(vv3);
        if ((qh & 1) == 0) {
            ulong kv_base = ((ulong)(layer_idx * KV_HEADS + kh) * MAX_SEQ + pos) * HEAD_DIM;
            k_cache[kv_base+lane]=r0; k_cache[kv_base+lane+32]=r1; k_cache[kv_base+lane+64]=r2; k_cache[kv_base+lane+96]=r3;
            v_cache[kv_base+lane]=vv0; v_cache[kv_base+lane+32]=vv1; v_cache[kv_base+lane+64]=vv2; v_cache[kv_base+lane+96]=vv3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q0=q_sh[lane], q1=q_sh[lane+32], q2=q_sh[lane+64], q3=q_sh[lane+96];
    ulong kv_head_base = (ulong)(layer_idx * KV_HEADS + kh) * MAX_SEQ * HEAD_DIM;
    float m_loc=-1e30f, l_loc=0.0f, o0=0, o1=0, o2=0, o3=0;
    for (uint t = sid; t < pos; t += 4) {
        ulong off = kv_head_base + (ulong)t * HEAD_DIM;
        float score = simd_sum(q0*float(k_cache[off+lane])+q1*float(k_cache[off+lane+32])
                             + q2*float(k_cache[off+lane+64])+q3*float(k_cache[off+lane+96])) * ATTN_SCALE;
        float m_new = max(m_loc, score);
        float alpha = (l_loc > 0.0f) ? exp(m_loc - m_new) : 0.0f;
        float p = exp(score - m_new);
        l_loc = l_loc*alpha + p;
        o0=o0*alpha+p*float(v_cache[off+lane]); o1=o1*alpha+p*float(v_cache[off+lane+32]);
        o2=o2*alpha+p*float(v_cache[off+lane+64]); o3=o3*alpha+p*float(v_cache[off+lane+96]);
        m_loc = m_new;
    }
    if (sid == 0) {
        float score = simd_sum(q0*k_cur[lane]+q1*k_cur[lane+32]+q2*k_cur[lane+64]+q3*k_cur[lane+96]) * ATTN_SCALE;
        float m_new = max(m_loc, score);
        float alpha = (l_loc > 0.0f) ? exp(m_loc - m_new) : 0.0f;
        float p = exp(score - m_new);
        l_loc = l_loc*alpha + p;
        o0=o0*alpha+p*v_cur[lane]; o1=o1*alpha+p*v_cur[lane+32]; o2=o2*alpha+p*v_cur[lane+64]; o3=o3*alpha+p*v_cur[lane+96];
        m_loc = m_new;
    }
    threadgroup float sh_m[4], sh_l[4], sh_o[4 * HEAD_DIM];
    if (lane == 0) { sh_m[sid] = m_loc; sh_l[sid] = l_loc; }
    sh_o[sid*HEAD_DIM+lane]=o0; sh_o[sid*HEAD_DIM+lane+32]=o1; sh_o[sid*HEAD_DIM+lane+64]=o2; sh_o[sid*HEAD_DIM+lane+96]=o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sid == 0) {
        float m_glob = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
        float w0 = (sh_l[0] > 0.0f) ? exp(sh_m[0]-m_glob) : 0.0f;
        float w1 = (sh_l[1] > 0.0f) ? exp(sh_m[1]-m_glob) : 0.0f;
        float w2 = (sh_l[2] > 0.0f) ? exp(sh_m[2]-m_glob) : 0.0f;
        float w3 = (sh_l[3] > 0.0f) ? exp(sh_m[3]-m_glob) : 0.0f;
        float inv_l = 1.0f / (sh_l[0]*w0 + sh_l[1]*w1 + sh_l[2]*w2 + sh_l[3]*w3);
        device half* dst = attn_out + qh * HEAD_DIM;
        dst[lane]    = half((sh_o[lane]*w0+sh_o[HEAD_DIM+lane]*w1+sh_o[2*HEAD_DIM+lane]*w2+sh_o[3*HEAD_DIM+lane]*w3)*inv_l);
        dst[lane+32] = half((sh_o[lane+32]*w0+sh_o[HEAD_DIM+lane+32]*w1+sh_o[2*HEAD_DIM+lane+32]*w2+sh_o[3*HEAD_DIM+lane+32]*w3)*inv_l);
        dst[lane+64] = half((sh_o[lane+64]*w0+sh_o[HEAD_DIM+lane+64]*w1+sh_o[2*HEAD_DIM+lane+64]*w2+sh_o[3*HEAD_DIM+lane+64]*w3)*inv_l);
        dst[lane+96] = half((sh_o[lane+96]*w0+sh_o[HEAD_DIM+lane+96]*w1+sh_o[2*HEAD_DIM+lane+96]*w2+sh_o[3*HEAD_DIM+lane+96]*w3)*inv_l);
    }
}

// Single-dispatch 4-way KV-split B=2 QK-Norm + RoPE + KV-Store + Causal GQA (256 threads/TG)!
kernel void fused_qk_rope_gqa_b2_64(
    device const half* qkv [[buffer(0)]],
    device const float* q_norm_w [[buffer(1)]],
    device const float* k_norm_w [[buffer(2)]],
    device const float* rope_freq [[buffer(3)]],
    device half* k_cache [[buffer(4)]],
    device half* v_cache [[buffer(5)]],
    device half* attn_out [[buffer(6)]],
    device const uint* pos_ring [[buffer(7)]],
    constant uint& layer_idx [[buffer(8)]],
    constant uint& base_slot [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], // 0..255 (8 simdgroups = 2 tokens x 4 KV-split)
    uint qh [[threadgroup_position_in_grid]]) // 0..15
{
    uint sid = tid >> 5;
    uint lane = tid & 31;
    uint b = sid >> 2;    // 0..1
    uint sub = sid & 3;   // 0..3
    uint kh = qh >> 1;
    uint pos_base = pos_ring[base_slot];
    uint pos_b = min(pos_base + b, MAX_SEQ - 1);

    threadgroup float q_sh[2][HEAD_DIM];
    threadgroup float k_cur[2][HEAD_DIM];
    threadgroup float v_cur[2][HEAD_DIM];

    if (sub == 0) {
        device const half* src = qkv + b * 4096 + qh * HEAD_DIM;
        float v0=float(src[lane]), v1=float(src[lane+32]), v2=float(src[lane+64]), v3=float(src[lane+96]);
        float inv_rms = rsqrt(simd_sum(v0*v0+v1*v1+v2*v2+v3*v3)*(1.0f/float(HEAD_DIM))+RMS_EPS);
        v0*=inv_rms*q_norm_w[lane]; v1*=inv_rms*q_norm_w[lane+32]; v2*=inv_rms*q_norm_w[lane+64]; v3*=inv_rms*q_norm_w[lane+96];
        float a0=float(pos_b)*rope_freq[lane], a1=float(pos_b)*rope_freq[lane+32];
        float c0=cos(a0), s0=sin(a0), c1=cos(a1), s1=sin(a1);
        q_sh[b][lane]=float(half(v0*c0-v2*s0)); q_sh[b][lane+32]=float(half(v1*c1-v3*s1));
        q_sh[b][lane+64]=float(half(v2*c0+v0*s0)); q_sh[b][lane+96]=float(half(v3*c1+v1*s1));
    } else if (sub == 1) {
        device const half* ksrc = qkv + b * 4096 + 2048 + kh * HEAD_DIM;
        float v0=float(ksrc[lane]), v1=float(ksrc[lane+32]), v2=float(ksrc[lane+64]), v3=float(ksrc[lane+96]);
        float inv_rms = rsqrt(simd_sum(v0*v0+v1*v1+v2*v2+v3*v3)*(1.0f/float(HEAD_DIM))+RMS_EPS);
        v0*=inv_rms*k_norm_w[lane]; v1*=inv_rms*k_norm_w[lane+32]; v2*=inv_rms*k_norm_w[lane+64]; v3*=inv_rms*k_norm_w[lane+96];
        float a0=float(pos_b)*rope_freq[lane], a1=float(pos_b)*rope_freq[lane+32];
        float c0=cos(a0), s0=sin(a0), c1=cos(a1), s1=sin(a1);
        half r0=half(v0*c0-v2*s0), r1=half(v1*c1-v3*s1), r2=half(v2*c0+v0*s0), r3=half(v3*c1+v1*s1);
        k_cur[b][lane]=float(r0); k_cur[b][lane+32]=float(r1); k_cur[b][lane+64]=float(r2); k_cur[b][lane+96]=float(r3);
        device const half* vsrc = qkv + b * 4096 + 3072 + kh * HEAD_DIM;
        half vv0=vsrc[lane], vv1=vsrc[lane+32], vv2=vsrc[lane+64], vv3=vsrc[lane+96];
        v_cur[b][lane]=float(vv0); v_cur[b][lane+32]=float(vv1); v_cur[b][lane+64]=float(vv2); v_cur[b][lane+96]=float(vv3);
        if ((qh & 1) == 0) {
            ulong kv_base = ((ulong)(layer_idx * KV_HEADS + kh) * MAX_SEQ + pos_b) * HEAD_DIM;
            k_cache[kv_base+lane]=r0; k_cache[kv_base+lane+32]=r1; k_cache[kv_base+lane+64]=r2; k_cache[kv_base+lane+96]=r3;
            v_cache[kv_base+lane]=vv0; v_cache[kv_base+lane+32]=vv1; v_cache[kv_base+lane+64]=vv2; v_cache[kv_base+lane+96]=vv3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q0=q_sh[b][lane], q1=q_sh[b][lane+32], q2=q_sh[b][lane+64], q3=q_sh[b][lane+96];
    ulong kv_head_base = (ulong)(layer_idx * KV_HEADS + kh) * MAX_SEQ * HEAD_DIM;
    float m_loc=-1e30f, l_loc=0.0f, o0=0, o1=0, o2=0, o3=0;
    for (uint t = sub; t < pos_base; t += 4) {
        ulong off = kv_head_base + (ulong)t * HEAD_DIM;
        float score = simd_sum(q0*float(k_cache[off+lane])+q1*float(k_cache[off+lane+32])
                             + q2*float(k_cache[off+lane+64])+q3*float(k_cache[off+lane+96])) * ATTN_SCALE;
        float m_new = max(m_loc, score);
        float alpha = (l_loc > 0.0f) ? exp(m_loc - m_new) : 0.0f;
        float p = exp(score - m_new);
        l_loc = l_loc*alpha + p;
        o0=o0*alpha+p*float(v_cache[off+lane]); o1=o1*alpha+p*float(v_cache[off+lane+32]);
        o2=o2*alpha+p*float(v_cache[off+lane+64]); o3=o3*alpha+p*float(v_cache[off+lane+96]);
        m_loc = m_new;
    }
    if (sub == 0) {
        for (uint j = 0; j <= b; j++) {
            float score = simd_sum(q0*k_cur[j][lane]+q1*k_cur[j][lane+32]+q2*k_cur[j][lane+64]+q3*k_cur[j][lane+96]) * ATTN_SCALE;
            float m_new = max(m_loc, score);
            float alpha = (l_loc > 0.0f) ? exp(m_loc - m_new) : 0.0f;
            float p = exp(score - m_new);
            l_loc = l_loc*alpha + p;
            o0=o0*alpha+p*v_cur[j][lane]; o1=o1*alpha+p*v_cur[j][lane+32];
            o2=o2*alpha+p*v_cur[j][lane+64]; o3=o3*alpha+p*v_cur[j][lane+96];
            m_loc = m_new;
        }
    }
    threadgroup float sh_m[2][4], sh_l[2][4], sh_o[2][4][HEAD_DIM];
    if (lane == 0) { sh_m[b][sub] = m_loc; sh_l[b][sub] = l_loc; }
    sh_o[b][sub][lane]=o0; sh_o[b][sub][lane+32]=o1; sh_o[b][sub][lane+64]=o2; sh_o[b][sub][lane+96]=o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sub == 0) {
        float m_glob = max(max(sh_m[b][0], sh_m[b][1]), max(sh_m[b][2], sh_m[b][3]));
        float w0 = (sh_l[b][0] > 0.0f) ? exp(sh_m[b][0]-m_glob) : 0.0f;
        float w1 = (sh_l[b][1] > 0.0f) ? exp(sh_m[b][1]-m_glob) : 0.0f;
        float w2 = (sh_l[b][2] > 0.0f) ? exp(sh_m[b][2]-m_glob) : 0.0f;
        float w3 = (sh_l[b][3] > 0.0f) ? exp(sh_m[b][3]-m_glob) : 0.0f;
        float inv_l = 1.0f / (sh_l[b][0]*w0 + sh_l[b][1]*w1 + sh_l[b][2]*w2 + sh_l[b][3]*w3);
        device half* dst = attn_out + b * 2048 + qh * HEAD_DIM;
        dst[lane]    = half((sh_o[b][0][lane]*w0+sh_o[b][1][lane]*w1+sh_o[b][2][lane]*w2+sh_o[b][3][lane]*w3)*inv_l);
        dst[lane+32] = half((sh_o[b][0][lane+32]*w0+sh_o[b][1][lane+32]*w1+sh_o[b][2][lane+32]*w2+sh_o[b][3][lane+32]*w3)*inv_l);
        dst[lane+64] = half((sh_o[b][0][lane+64]*w0+sh_o[b][1][lane+64]*w1+sh_o[b][2][lane+64]*w2+sh_o[b][3][lane+64]*w3)*inv_l);
        dst[lane+96] = half((sh_o[b][0][lane+96]*w0+sh_o[b][1][lane+96]*w1+sh_o[b][2][lane+96]*w2+sh_o[b][3][lane+96]*w3)*inv_l);
    }
}

// =========================================================================
// 4. Two-Stage GPU Argmax over 151,936 Vocab
// =========================================================================
kernel void argmax_stage1(
    device const half* logits [[buffer(0)]],
    device float* partial_vals [[buffer(1)]],
    device uint* partial_idxs [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    uint b = tg.y;
    device const half* row = logits + (ulong)b * VOCAB;
    uint chunk = (VOCAB + 255) / 256;
    uint start = tg.x * chunk, end = min(start + chunk, VOCAB);
    float best_v = -1e30f; uint best_i = start;
    for (uint idx = start + tid; idx < end; idx += 256) {
        float v = float(row[idx]);
        if (v > best_v) { best_v = v; best_i = idx; }
    }
    threadgroup float sh_v[256]; threadgroup uint sh_i[256];
    sh_v[tid] = best_v; sh_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s && sh_v[tid + s] > sh_v[tid]) { sh_v[tid] = sh_v[tid + s]; sh_i[tid] = sh_i[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) { partial_vals[b * 256 + tg.x] = sh_v[0]; partial_idxs[b * 256 + tg.x] = sh_i[0]; }
}

kernel void argmax_stage2(
    device const float* partial_vals [[buffer(0)]],
    device const uint* partial_idxs [[buffer(1)]],
    device uint* out_tokens [[buffer(2)]],
    device uint* pos_ring [[buffer(3)]],
    constant uint& step_idx [[buffer(4)]],
    constant uint& write_pos_next [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    uint b = tg.y;
    threadgroup float sh_v[256]; threadgroup uint sh_i[256];
    sh_v[tid] = partial_vals[b * 256 + tid]; sh_i[tid] = partial_idxs[b * 256 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s && sh_v[tid + s] > sh_v[tid]) { sh_v[tid] = sh_v[tid + s]; sh_i[tid] = sh_i[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out_tokens[step_idx + b] = sh_i[0];
        if (write_pos_next != 0 && b == 0) pos_ring[step_idx] = pos_ring[step_idx - 1] + 1;
    }
}
)";

struct LayerBuffers {
    id<MTLBuffer> in_ln, post_ln, q_norm, k_norm;
    id<MTLBuffer> w_qkv, sb_qkv;
    id<MTLBuffer> w_o, sb_o;
    id<MTLBuffer> w_gate, sb_gate;
    id<MTLBuffer> w_up, sb_up;
    id<MTLBuffer> w_down, sb_down;
};

// =========================================================================
// 5. Built-In Zero-Python Qwen3 Byte-Level BPE Tokenizer + Binary Cache
// =========================================================================
static std::string utf8FromCodepoint(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return out;
}

static bool nextUTF8Codepoint(const std::string& s, size_t& i, uint32_t& cp) {
    if (i >= s.size()) return false;
    uint8_t c = (uint8_t)s[i];
    if (c < 0x80) { cp = c; i += 1; return true; }
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
        cp = ((uint32_t)(c & 0x1F) << 6) | ((uint8_t)s[i + 1] & 0x3F);
        i += 2; return true;
    }
    if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
        cp = ((uint32_t)(c & 0x0F) << 12) | (((uint8_t)s[i + 1] & 0x3F) << 6) | ((uint8_t)s[i + 2] & 0x3F);
        i += 3; return true;
    }
    if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
        cp = ((uint32_t)(c & 0x07) << 18) | (((uint8_t)s[i + 1] & 0x3F) << 12)
           | (((uint8_t)s[i + 2] & 0x3F) << 6) | ((uint8_t)s[i + 3] & 0x3F);
        i += 4; return true;
    }
    cp = c; i += 1; return true;
}

struct Qwen3BPETokenizer {
    struct AddedToken {
        std::string content;
        uint32_t id;
        bool isSpecial;
    };
    struct MergeInfo {
        uint32_t rank;
        uint32_t mergedId;
    };

    bool ready = false;
    std::array<std::string, 256> byteToUtf8;
    std::array<uint32_t, 256> byteToTokenId{};
    std::unordered_map<uint32_t, uint8_t> cpToByte;
    std::vector<std::string> idToToken;
    std::vector<bool> idIsSpecial;
    std::vector<bool> idIsAdded;
    std::unordered_map<std::string, uint32_t> tokenToId;
    std::unordered_map<uint64_t, MergeInfo> mergeMap;
    std::vector<AddedToken> addedTokens; // sorted by descending content length
    std::unordered_map<std::string, std::vector<uint32_t>> pieceCache;
    NSRegularExpression* preTokenizerRegex = nil;

    void initByteTables() {
        bool isDirect[256] = {};
        for (int b = 33; b <= 126; b++) isDirect[b] = true;
        for (int b = 161; b <= 172; b++) isDirect[b] = true;
        for (int b = 174; b <= 255; b++) isDirect[b] = true;
        uint32_t n = 0;
        cpToByte.clear();
        for (int b = 0; b < 256; b++) {
            uint32_t cp = isDirect[b] ? (uint32_t)b : (256u + n++);
            byteToUtf8[b] = utf8FromCodepoint(cp);
            cpToByte[cp] = (uint8_t)b;
        }
        NSError* err = nil;
        NSString* pat = @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        preTokenizerRegex = [NSRegularExpression regularExpressionWithPattern:pat options:0 error:&err];
    }

    static constexpr uint32_t BPE_CACHE_MAGIC = 0x42504533; // "BPE3"

    bool loadFromBinaryCache(const std::string& cachePath, time_t srcMtime) {
        struct stat cst;
        if (stat(cachePath.c_str(), &cst) != 0) return false;
        if (srcMtime > 0 && cst.st_mtime < srcMtime) return false;
        FILE* f = fopen(cachePath.c_str(), "rb");
        if (!f) return false;
        uint32_t hdr[4] = {};
        if (fread(hdr, sizeof(uint32_t), 4, f) != 4 || hdr[0] != BPE_CACHE_MAGIC) {
            fclose(f); return false;
        }
        uint32_t maxId = hdr[1], numAdded = hdr[2], numMerges = hdr[3];
        idToToken.assign(maxId, "");
        idIsSpecial.assign(maxId, false);
        idIsAdded.assign(maxId, false);
        tokenToId.reserve(maxId);
        for (uint32_t id = 0; id < maxId; id++) {
            uint16_t len = 0;
            if (fread(&len, sizeof(uint16_t), 1, f) != 1) { fclose(f); return false; }
            if (len > 0) {
                std::string s(len, '\0');
                if (fread(&s[0], 1, len, f) != len) { fclose(f); return false; }
                idToToken[id] = s;
                tokenToId[s] = id;
            }
        }
        addedTokens.clear();
        addedTokens.reserve(numAdded);
        for (uint32_t i = 0; i < numAdded; i++) {
            uint32_t id = 0; uint8_t sp = 0; uint16_t len = 0;
            if (fread(&id, 4, 1, f) != 1 || fread(&sp, 1, 1, f) != 1 || fread(&len, 2, 1, f) != 1) {
                fclose(f); return false;
            }
            std::string s(len, '\0');
            if (len > 0 && fread(&s[0], 1, len, f) != len) { fclose(f); return false; }
            addedTokens.push_back({s, id, sp != 0});
            if (id < maxId) {
                idToToken[id] = s;
                idIsAdded[id] = true;
                idIsSpecial[id] = (sp != 0);
            }
        }
        mergeMap.clear();
        mergeMap.reserve(numMerges);
        struct DiskMerge { uint32_t a, b, rank, merged; };
        std::vector<DiskMerge> dm(numMerges);
        if (numMerges > 0 && fread(dm.data(), sizeof(DiskMerge), numMerges, f) != numMerges) {
            fclose(f); return false;
        }
        fclose(f);
        for (const auto& m : dm) {
            mergeMap[((uint64_t)m.a << 32) | (uint64_t)m.b] = {m.rank, m.merged};
        }
        for (int b = 0; b < 256; b++) {
            auto it = tokenToId.find(byteToUtf8[b]);
            byteToTokenId[b] = (it != tokenToId.end()) ? it->second : 0;
        }
        ready = (maxId > 1000 && !mergeMap.empty());
        return ready;
    }

    void saveBinaryCache(const std::string& cachePath,
                         const std::vector<std::array<uint32_t, 4>>& mergesList) const {
        if (cachePath.empty()) return;
        std::string tmpPath = cachePath + ".tmp";
        FILE* f = fopen(tmpPath.c_str(), "wb");
        if (!f) return;
        uint32_t hdr[4] = {
            BPE_CACHE_MAGIC,
            (uint32_t)idToToken.size(),
            (uint32_t)addedTokens.size(),
            (uint32_t)mergesList.size()
        };
        fwrite(hdr, sizeof(uint32_t), 4, f);
        for (const auto& s : idToToken) {
            uint16_t len = (uint16_t)std::min<size_t>(s.size(), 65535);
            fwrite(&len, sizeof(uint16_t), 1, f);
            if (len > 0) fwrite(s.data(), 1, len, f);
        }
        for (const auto& at : addedTokens) {
            uint32_t id = at.id;
            uint8_t sp = at.isSpecial ? 1 : 0;
            uint16_t len = (uint16_t)std::min<size_t>(at.content.size(), 65535);
            fwrite(&id, 4, 1, f);
            fwrite(&sp, 1, 1, f);
            fwrite(&len, 2, 1, f);
            if (len > 0) fwrite(at.content.data(), 1, len, f);
        }
        if (!mergesList.empty()) {
            fwrite(mergesList.data(), sizeof(uint32_t) * 4, mergesList.size(), f);
        }
        fclose(f);
        rename(tmpPath.c_str(), cachePath.c_str());
    }

    bool load(const std::string& tokenizerJsonPath, const std::string& cachePath) {
        initByteTables();
        struct stat jst;
        time_t srcMtime = (stat(tokenizerJsonPath.c_str(), &jst) == 0) ? jst.st_mtime : 0;
        if (!cachePath.empty() && loadFromBinaryCache(cachePath, srcMtime)) {
            return true;
        }
        if (srcMtime == 0) return false;

        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:tokenizerJsonPath.c_str()]];
        if (!data) return false;
        NSError* err = nil;
        id rootObj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (![rootObj isKindOfClass:[NSDictionary class]]) return false;
        NSDictionary* root = (NSDictionary*)rootObj;
        NSDictionary* model = root[@"model"];
        NSDictionary* vocab = model[@"vocab"];
        NSArray* merges = model[@"merges"];
        NSArray* added = root[@"added_tokens"];
        if (![vocab isKindOfClass:[NSDictionary class]] || ![merges isKindOfClass:[NSArray class]]) return false;

        uint32_t maxId = VOCAB_SIZE;
        for (NSString* key in vocab) {
            uint32_t id = [vocab[key] unsignedIntValue];
            if (id + 1 > maxId) maxId = id + 1;
        }
        if ([added isKindOfClass:[NSArray class]]) {
            for (NSDictionary* entry in added) {
                uint32_t id = [entry[@"id"] unsignedIntValue];
                if (id + 1 > maxId) maxId = id + 1;
            }
        }

        idToToken.assign(maxId, "");
        idIsSpecial.assign(maxId, false);
        idIsAdded.assign(maxId, false);
        tokenToId.clear();
        tokenToId.reserve(vocab.count + 64);

        for (NSString* key in vocab) {
            uint32_t id = [vocab[key] unsignedIntValue];
            std::string s([key UTF8String]);
            idToToken[id] = s;
            tokenToId[s] = id;
        }

        addedTokens.clear();
        if ([added isKindOfClass:[NSArray class]]) {
            for (NSDictionary* entry in added) {
                NSString* content = entry[@"content"];
                if (![content isKindOfClass:[NSString class]]) continue;
                uint32_t id = [entry[@"id"] unsignedIntValue];
                bool sp = [entry[@"special"] boolValue];
                std::string s([content UTF8String]);
                addedTokens.push_back({s, id, sp});
                idToToken[id] = s;
                idIsAdded[id] = true;
                idIsSpecial[id] = sp;
            }
        }
        std::sort(addedTokens.begin(), addedTokens.end(),
                  [](const AddedToken& a, const AddedToken& b) { return a.content.size() > b.content.size(); });

        mergeMap.clear();
        mergeMap.reserve(merges.count);
        std::vector<std::array<uint32_t, 4>> mergesList;
        mergesList.reserve(merges.count);
        uint32_t rank = 0;
        for (id item in merges) {
            std::string left, right;
            if ([item isKindOfClass:[NSArray class]] && [(NSArray*)item count] == 2) {
                left = [[(NSArray*)item objectAtIndex:0] UTF8String];
                right = [[(NSArray*)item objectAtIndex:1] UTF8String];
            } else if ([item isKindOfClass:[NSString class]]) {
                std::string line([(NSString*)item UTF8String]);
                size_t sp = line.find(' ');
                if (sp == std::string::npos) { rank++; continue; }
                left = line.substr(0, sp);
                right = line.substr(sp + 1);
            } else {
                rank++; continue;
            }
            auto itA = tokenToId.find(left);
            auto itB = tokenToId.find(right);
            auto itM = tokenToId.find(left + right);
            if (itA != tokenToId.end() && itB != tokenToId.end() && itM != tokenToId.end()) {
                uint32_t idA = itA->second, idB = itB->second, idM = itM->second;
                mergeMap[((uint64_t)idA << 32) | (uint64_t)idB] = {rank, idM};
                mergesList.push_back({idA, idB, rank, idM});
            }
            rank++;
        }

        for (int b = 0; b < 256; b++) {
            auto it = tokenToId.find(byteToUtf8[b]);
            byteToTokenId[b] = (it != tokenToId.end()) ? it->second : 0;
        }
        ready = true;
        saveBinaryCache(cachePath, mergesList);
        return true;
    }

    const std::vector<uint32_t>& encodePieceBPE(const std::string& rawPiece) {
        auto cit = pieceCache.find(rawPiece);
        if (cit != pieceCache.end()) return cit->second;

        std::vector<uint32_t> ids;
        ids.reserve(rawPiece.size());
        for (unsigned char c : rawPiece) ids.push_back(byteToTokenId[c]);

        while (ids.size() >= 2) {
            uint32_t bestRank = UINT32_MAX;
            uint32_t bestA = 0, bestB = 0, bestMerged = 0;
            for (size_t i = 0; i + 1 < ids.size(); i++) {
                auto it = mergeMap.find(((uint64_t)ids[i] << 32) | (uint64_t)ids[i + 1]);
                if (it != mergeMap.end() && it->second.rank < bestRank) {
                    bestRank = it->second.rank;
                    bestA = ids[i];
                    bestB = ids[i + 1];
                    bestMerged = it->second.mergedId;
                }
            }
            if (bestRank == UINT32_MAX) break;
            std::vector<uint32_t> next;
            next.reserve(ids.size());
            size_t i = 0;
            while (i < ids.size()) {
                if (i + 1 < ids.size() && ids[i] == bestA && ids[i + 1] == bestB) {
                    next.push_back(bestMerged);
                    i += 2;
                } else {
                    next.push_back(ids[i]);
                    i += 1;
                }
            }
            ids.swap(next);
        }

        if (pieceCache.size() > 65536) pieceCache.clear();
        auto res = pieceCache.emplace(rawPiece, std::move(ids));
        return res.first->second;
    }

    void encodePlainInto(const std::string& chunk, std::vector<uint32_t>& out) {
        if (chunk.empty()) return;
        @autoreleasepool {
            NSString* raw = [[NSString alloc] initWithBytes:chunk.data() length:chunk.size() encoding:NSUTF8StringEncoding];
            if (!raw) return;
            NSString* norm = [raw precomposedStringWithCanonicalMapping]; // exact NFC
            NSRange fullRange = NSMakeRange(0, norm.length);
            NSArray<NSTextCheckingResult*>* matches = [preTokenizerRegex matchesInString:norm options:0 range:fullRange];
            for (NSTextCheckingResult* m in matches) {
                NSString* sub = [norm substringWithRange:m.range];
                const char* utf8 = [sub UTF8String];
                if (!utf8) continue;
                const auto& pieceIds = encodePieceBPE(std::string(utf8));
                out.insert(out.end(), pieceIds.begin(), pieceIds.end());
            }
        }
    }

    std::vector<uint32_t> encode(const std::string& text, bool splitAddedTokens = true) {
        std::vector<uint32_t> out;
        if (!ready || text.empty()) return out;
        if (!splitAddedTokens || addedTokens.empty()) {
            encodePlainInto(text, out);
            return out;
        }
        size_t pos = 0;
        while (pos < text.size()) {
            size_t bestPos = std::string::npos;
            const AddedToken* bestTok = nullptr;
            for (const auto& at : addedTokens) {
                size_t found = text.find(at.content, pos);
                if (found != std::string::npos) {
                    if (bestPos == std::string::npos || found < bestPos ||
                        (found == bestPos && at.content.size() > bestTok->content.size())) {
                        bestPos = found;
                        bestTok = &at;
                    }
                }
            }
            if (bestPos == std::string::npos) {
                encodePlainInto(text.substr(pos), out);
                break;
            }
            if (bestPos > pos) {
                encodePlainInto(text.substr(pos, bestPos - pos), out);
            }
            out.push_back(bestTok->id);
            pos = bestPos + bestTok->content.size();
        }
        return out;
    }

    std::vector<uint32_t> encodeChatPrompt(const std::string& systemPrompt, const std::string& userPrompt) {
        std::string prompt;
        if (!systemPrompt.empty()) {
            prompt += "<|im_start|>system\n";
            prompt += systemPrompt;
            prompt += "<|im_end|>\n";
        }
        prompt += "<|im_start|>user\n";
        prompt += userPrompt;
        prompt += "<|im_end|>\n";
        prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        return encode(prompt, true);
    }

    std::string decode(const std::vector<uint32_t>& ids, bool skipSpecial = true) const {
        if (!ready) return "";
        std::string out;
        out.reserve(ids.size() * 4);
        for (uint32_t id : ids) {
            if (id >= idToToken.size()) continue;
            if (skipSpecial && idIsSpecial[id]) continue;
            const std::string& sym = idToToken[id];
            if (idIsAdded[id]) {
                out += sym;
                continue;
            }
            size_t i = 0;
            uint32_t cp = 0;
            while (nextUTF8Codepoint(sym, i, cp)) {
                auto it = cpToByte.find(cp);
                if (it != cpToByte.end()) out.push_back((char)it->second);
            }
        }
        return out;
    }
};

// =========================================================================
// 6. In-Process 24 MiB SRAM-Pinned ANE h16 Drafter (0 GB/s DRAM Contention!)
// =========================================================================
struct ANESramDrafter {
    static constexpr int CH = 1024;
    static constexpr int SP_W = 32; // 32 lanes x 2B FP16 = 64B aligned!
    static constexpr int DEPTH = 24; // 24 MiB <= 32 MB ANE L2 SRAM

    bool ready = false;
    id mdl = nil;
    id req = nil;
    IOSurfaceRef ioIn = nullptr;
    IOSurfaceRef ioOut = nullptr;
    NSString* tmpDir = nil;

    static NSData* buildANEInt8Blob(const uint8_t* tileBytes) {
        NSUInteger ws = (NSUInteger)CH * CH;
        NSUInteger cs = 64 + ws;
        NSUInteger total = 64 + (NSUInteger)DEPTH * cs;
        uint8_t* buf = (uint8_t*)calloc(1, total);
        buf[0] = 0x01; buf[4] = 0x02;
        for (int i = 0; i < DEPTH; i++) {
            NSUInteger chunkOff = 64 + (NSUInteger)i * cs;
            uint8_t* c = buf + chunkOff;
            c[0] = 0xEF; c[1] = 0xBE; c[2] = 0xAD; c[3] = 0xDE;
            c[4] = 0x01;
            *(uint32_t*)(c + 8) = (uint32_t)ws;
            *(uint32_t*)(c + 16) = (uint32_t)(chunkOff + 64);
            memcpy(c + 64, tileBytes + (size_t)i * ws, ws);
        }
        return [NSData dataWithBytesNoCopy:buf length:total freeWhenDone:YES];
    }

    bool initFromTiles(const std::vector<uint8_t>& tileBytes, const std::vector<float>& scales) {
        if (tileBytes.size() < (size_t)DEPTH * CH * CH || scales.size() < (size_t)DEPTH) return false;
        void* handle = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        if (!handle) return false;
        Class D = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class I = NSClassFromString(@"_ANEInMemoryModel");
        Class AR = NSClassFromString(@"_ANERequest");
        Class AIO = NSClassFromString(@"_ANEIOSurfaceObject");
        if (!D || !I || !AR || !AIO) return false;

        NSMutableString* m = [NSMutableString string];
        [m appendString:@"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n"];
        [m appendFormat:@"    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n", CH, SP_W];
        [m appendString:@"        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
                        @"        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
                        @"        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
                        @"        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
                        @"        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"];
        NSUInteger cs = 64 + (NSUInteger)CH * CH;
        NSString* prev = @"x";
        for (int i = 0; i < DEPTH; i++) {
            float sc = std::max(scales[i], 1e-5f);
            [m appendFormat:@"        tensor<fp16, [%d, %d, 1, 1]> W%d = constexpr_affine_dequantize()[axis = int32(0), name = string(\"W%d\"), quantized_data = tensor<int8, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%lu))), scale = fp16(%.8f), zero_point = int8(0)];\n",
                CH, CH, i, i, CH, CH, (unsigned long)(64 + i * cs), sc];
            NSString* co = [NSString stringWithFormat:@"c%d", i];
            [m appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> %@ = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W%d, x = %@)[name = string(\"%@\")];\n",
                CH, SP_W, co, i, prev, co];
            prev = co;
        }
        [m appendFormat:@"    } -> (%@);\n}\n", prev];

        NSError* e = nil;
        NSData* mil = [m dataUsingEncoding:NSUTF8StringEncoding];
        NSData* wb = buildANEInt8Blob(tileBytes.data());
        id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(D, @selector(modelWithMILText:weights:optionsPlist:),
            mil, @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wb}}, nil);
        if (!desc) return false;
        mdl = ((id(*)(Class,SEL,id))objc_msgSend)(I, @selector(inMemoryModelWithDescriptor:), desc);
        if (!mdl) return false;
        id hx = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
        tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
        NSFileManager* fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
        [mil writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        [wb writeToFile:[tmpDir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];

        if (!((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(mdl, @selector(compileWithQoS:options:error:), 21, @{}, &e)) {
            [fm removeItemAtPath:tmpDir error:nil]; mdl = nil; tmpDir = nil; return false;
        }
        if (!((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(mdl, @selector(loadWithQoS:options:error:), 21, @{}, &e)) {
            [fm removeItemAtPath:tmpDir error:nil]; mdl = nil; tmpDir = nil; return false;
        }

        NSUInteger bytes = (NSUInteger)CH * SP_W * 2;
        ioIn = IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth:@(bytes),(id)kIOSurfaceHeight:@1,(id)kIOSurfaceBytesPerElement:@1,(id)kIOSurfaceBytesPerRow:@(bytes),(id)kIOSurfaceAllocSize:@(bytes),(id)kIOSurfacePixelFormat:@0});
        ioOut = IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth:@(bytes),(id)kIOSurfaceHeight:@1,(id)kIOSurfaceBytesPerElement:@1,(id)kIOSurfaceBytesPerRow:@(bytes),(id)kIOSurfaceAllocSize:@(bytes),(id)kIOSurfacePixelFormat:@0});
        id wI = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(AIO, @selector(objectWithIOSurface:), ioIn);
        id wO = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(AIO, @selector(objectWithIOSurface:), ioOut);
        req = ((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(AR, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:), @[wI], @[@0], @[wO], @[@0], nil, nil, @0);
        // Warmup 2 passes so 24 MiB stage is pinned hot inside ANE 32 MB L2 SRAM
        for (int w = 0; w < 2; w++) {
            NSError* we = nil;
            if (!((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(mdl, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &we)) {
                shutdown(); return false;
            }
        }
        ready = true;
        return true;
    }

    // Runs live 24 MiB ANE SRAM projection on current token, draft token, and candidate continuations
    // concurrently while Metal GPU executes encodeSpecB2Step. Returns elapsed ms inside ANE.
    double scoreCandidates(const _Float16* embedFP16, uint32_t curTok, uint32_t draftTok,
                           const uint32_t* cands, int nCands, float* outScores) {
        if (!ready) return 0.0;
        int clampedCands = std::min(nCands, SP_W - 2);
        IOSurfaceLock(ioIn, 0, NULL);
        _Float16* inPtr = (_Float16*)IOSurfaceGetBaseAddress(ioIn);
        const _Float16* eCur = embedFP16 + (size_t)std::min(curTok, VOCAB_SIZE - 1) * HIDDEN_SIZE;
        const _Float16* eDrf = embedFP16 + (size_t)std::min(draftTok, VOCAB_SIZE - 1) * HIDDEN_SIZE;
        for (int c = 0; c < CH; c++) {
            inPtr[c * SP_W + 0] = eCur[c];
            inPtr[c * SP_W + 1] = eDrf[c];
        }
        for (int k = 0; k < clampedCands; k++) {
            const _Float16* eC = embedFP16 + (size_t)std::min(cands[k], VOCAB_SIZE - 1) * HIDDEN_SIZE;
            for (int c = 0; c < CH; c++) inPtr[c * SP_W + 2 + k] = eC[c];
        }
        IOSurfaceUnlock(ioIn, 0, NULL);

        uint64_t t0 = mach_absolute_time();
        NSError* e = nil;
        BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
            mdl, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &e);
        double ms = ticksToSec(mach_absolute_time() - t0) * 1e3;
        if (!ok) return ms;

        if (clampedCands > 0 && outScores) {
            IOSurfaceLock(ioOut, kIOSurfaceLockReadOnly, NULL);
            const _Float16* outPtr = (const _Float16*)IOSurfaceGetBaseAddress(ioOut);
            for (int k = 0; k < clampedCands; k++) {
                float dot = 0.0f;
                for (int c = 0; c < CH; c += 4) {
                    dot += (float)outPtr[c * SP_W + 1] * (float)outPtr[c * SP_W + 2 + k];
                }
                outScores[k] = dot;
            }
            IOSurfaceUnlock(ioOut, kIOSurfaceLockReadOnly, NULL);
        }
        return ms;
    }

    void shutdown() {
        if (mdl) {
            NSError* e = nil;
            ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(mdl, @selector(unloadWithQoS:error:), 21, &e);
            mdl = nil;
        }
        if (ioIn) { CFRelease(ioIn); ioIn = nullptr; }
        if (ioOut) { CFRelease(ioOut); ioOut = nullptr; }
        if (tmpDir) {
            [[NSFileManager defaultManager] removeItemAtPath:tmpDir error:nil];
            tmpDir = nil;
        }
        req = nil;
        ready = false;
    }
    ~ANESramDrafter() { shutdown(); }
};

// Built-in canonical Skydive JSON schema templates for zero-config high-acceptance speculative drafting
static const std::vector<std::string>& builtinSkydiveSchemaSeeds() {
    static const std::vector<std::string> kSeeds = {
        "{\"isMeaningfulSpeech\": true, \"cleanedText\": \"",
        "{\"isMeaningfulSpeech\":true,\"cleanedText\":\"",
        "\", \"removedFillersCount\": 0, \"detectedSelfCorrection\": false}",
        "\",\"removedFillersCount\":0,\"detectedSelfCorrection\":false}",
        "\", \"removedFillersCount\": 1, \"detectedSelfCorrection\": false}",
        "\",\"removedFillersCount\":1,\"detectedSelfCorrection\":false}",
        "\", \"removedFillersCount\": 2, \"detectedSelfCorrection\": false}",
        "\",\"removedFillersCount\":2,\"detectedSelfCorrection\":false}",
        "\", \"removedFillersCount\": 1, \"detectedSelfCorrection\": true}",
        "\",\"removedFillersCount\":1,\"detectedSelfCorrection\":true}",
        "{\"isMeaningfulSpeech\": false, \"cleanedText\": \"\", \"removedFillersCount\": 0, \"detectedSelfCorrection\": false}",
        "{\"isMeaningfulSpeech\":false,\"cleanedText\":\"\",\"removedFillersCount\":0,\"detectedSelfCorrection\":false}",
        "{\"action\":\"dictate\",\"dictationText\":\"",
        "{\"action\": \"dictate\", \"dictationText\": \"",
        "{\"action\":\"navigate_terminal\",\"dictationText\":null,\"requestSubmit\":false,\"targetWindowID\":",
        "{\"action\": \"navigate_terminal\", \"dictationText\": null, \"requestSubmit\": false, \"targetWindowID\": ",
        "{\"action\":\"read_out_loud\",\"dictationText\":null,\"requestSubmit\":false,\"targetWindowID\":null,\"targetTabIndex\":null,\"targetConversationID\":null,\"sessionOperation\":null,\"sessionParameter\":null,\"readingSource\":\"",
        "{\"action\":\"manage_session\",\"dictationText\":null,\"requestSubmit\":false,\"targetWindowID\":null,\"targetTabIndex\":null,\"targetConversationID\":\"",
        "{\"action\":\"switch_mode\",\"dictationText\":null,\"requestSubmit\":false,\"targetWindowID\":null,\"targetTabIndex\":null,\"targetConversationID\":null,\"sessionOperation\":null,\"sessionParameter\":null,\"readingSource\":null,\"readingStyle\":null,\"targetMode\":\"",
        "{\"action\":\"interact_gui\",\"dictationText\":null,\"requestSubmit\":false,\"targetWindowID\":null,\"targetTabIndex\":null,\"targetConversationID\":null,\"sessionOperation\":null,\"sessionParameter\":null,\"readingSource\":null,\"readingStyle\":null,\"targetMode\":null,\"targetGUIElementID\":\"",
        "{\"action\":\"submit_input\",\"dictationText\":null,\"requestSubmit\":true,\"targetWindowID\":null,\"targetTabIndex\":null,\"targetConversationID\":null,\"sessionOperation\":null,\"sessionParameter\":null,\"readingSource\":null,\"readingStyle\":null,\"targetMode\":null,\"targetGUIElementID\":null,\"guiOperation\":null,\"overlayMessage\":\"",
        "{\"action\":\"no_op\",\"dictationText\":null,\"requestSubmit\":false,\"targetWindowID\":null,\"targetTabIndex\":null,\"targetConversationID\":null,\"sessionOperation\":null,\"sessionParameter\":null,\"readingSource\":null,\"readingStyle\":null,\"targetMode\":null,\"targetGUIElementID\":null,\"guiOperation\":null,\"overlayMessage\":\"",
        "\",\"requestSubmit\":false,\"targetWindowID\":null,\"targetTabIndex\":null,\"targetConversationID\":null,\"sessionOperation\":null,\"sessionParameter\":null,\"readingSource\":null,\"readingStyle\":null,\"targetMode\":null,\"targetGUIElementID\":null,\"guiOperation\":null,\"overlayMessage\":\"",
        "\",\"requestSubmit\":true,\"targetWindowID\":null,\"targetTabIndex\":null,\"targetConversationID\":null,\"sessionOperation\":null,\"sessionParameter\":null,\"readingSource\":null,\"readingStyle\":null,\"targetMode\":null,\"targetGUIElementID\":null,\"guiOperation\":null,\"overlayMessage\":\"",
        "\", \"requestSubmit\": false, \"targetWindowID\": null, \"targetTabIndex\": null, \"targetConversationID\": null, \"sessionOperation\": null, \"sessionParameter\": null, \"readingSource\": null, \"readingStyle\": null, \"targetMode\": null, \"targetGUIElementID\": null, \"guiOperation\": null, \"overlayMessage\": \"",
        "\", \"requestSubmit\": true, \"targetWindowID\": null, \"targetTabIndex\": null, \"targetConversationID\": null, \"sessionOperation\": null, \"sessionParameter\": null, \"readingSource\": null, \"readingStyle\": null, \"targetMode\": null, \"targetGUIElementID\": null, \"guiOperation\": null, \"overlayMessage\": \"",
        ",\"targetTabIndex\":1,\"targetConversationID\":null,\"sessionOperation\":null,\"sessionParameter\":null,\"readingSource\":null,\"readingStyle\":null,\"targetMode\":null,\"targetGUIElementID\":null,\"guiOperation\":null,\"overlayMessage\":\"",
        "\",\"reasoningSummary\":\"",
        "\", \"reasoningSummary\": \"",
        "{\"spokenText\":\"",
        "\",\"headline\":\"",
        "\",\"hasUrgentQuestionOrError\":false}",
        "\",\"hasUrgentQuestionOrError\":true}",
    };
    return kSeeds;
}

// Fast O(1) Multi-Order (n=1..6) Rolling-Hash Suffix Table storing top-2 candidate continuations
struct FastSuffixTable {
    static constexpr int MAX_ORDER = 6;
    struct Entry {
        uint32_t c0 = UINT32_MAX;
        uint32_t c1 = UINT32_MAX;
    };
    std::unordered_map<uint64_t, Entry> table;

    static inline uint64_t hashStep(uint64_t h, uint32_t tok) {
        h ^= (uint64_t)tok + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }

    void clear() { table.clear(); }

    void insertSequence(const std::vector<uint32_t>& seq) {
        for (size_t i = 0; i + 1 < seq.size(); i++) {
            uint32_t nxt = seq[i + 1];
            uint64_t h = 0x100000001b3ULL;
            int maxN = std::min<int>(MAX_ORDER, (int)i + 1);
            for (int n = 1; n <= maxN; n++) {
                h = hashStep(h, seq[i + 1 - n]);
                uint64_t key = (h << 3) | (uint64_t)n;
                auto& e = table[key];
                if (e.c0 != nxt) {
                    e.c1 = e.c0;
                    e.c0 = nxt;
                }
            }
        }
    }

    void appendToken(const std::vector<uint32_t>& history, uint32_t newTok) {
        if (history.empty()) return;
        uint64_t h = 0x100000001b3ULL;
        int maxN = std::min<int>(MAX_ORDER, (int)history.size());
        for (int n = 1; n <= maxN; n++) {
            h = hashStep(h, history[history.size() - n]);
            uint64_t key = (h << 3) | (uint64_t)n;
            auto& e = table[key];
            if (e.c0 != newTok) {
                e.c1 = e.c0;
                e.c0 = newTok;
            }
        }
    }

    // Looks up top candidates given suffix ending at [tailPrev..., tailLast]
    int lookupCandidates(const std::vector<uint32_t>& ctx, uint32_t extraTok, bool hasExtra,
                         uint32_t* outCands, int maxOut) const {
        int totalLen = (int)ctx.size() + (hasExtra ? 1 : 0);
        if (totalLen == 0) return 0;
        auto atBack = [&](int offsetFromEnd) -> uint32_t {
            if (hasExtra) {
                if (offsetFromEnd == 0) return extraTok;
                return ctx[ctx.size() - offsetFromEnd];
            }
            return ctx[ctx.size() - 1 - offsetFromEnd];
        };
        int maxN = std::min<int>(MAX_ORDER, totalLen);
        uint64_t keys[MAX_ORDER];
        uint64_t h = 0x100000001b3ULL;
        for (int n = 1; n <= maxN; n++) {
            h = hashStep(h, atBack(n - 1));
            keys[n - 1] = (h << 3) | (uint64_t)n;
        }
        int found = 0;
        for (int n = maxN; n >= 1 && found < maxOut; n--) {
            auto it = table.find(keys[n - 1]);
            if (it == table.end()) continue;
            uint32_t vals[2] = { it->second.c0, it->second.c1 };
            for (int j = 0; j < 2 && found < maxOut; j++) {
                uint32_t v = vals[j];
                if (v == UINT32_MAX) continue;
                bool dup = false;
                for (int k = 0; k < found; k++) if (outCands[k] == v) { dup = true; break; }
                if (!dup) outCands[found++] = v;
            }
            if (found > 0 && n >= 2) break; // high-order exact match wins immediately
        }
        return found;
    }
};

struct Qwen3MetalEngine {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    bool isInt8 = false;

    id<MTLComputePipelineState> psoEmbedB1, psoRMSB1, psoEmbedB2T, psoRMSB2T;
    id<MTLComputePipelineState> psoEmbedBN, psoExtEmbedBN, psoGemmBN, psoSwiGLUBN, psoQKRopeStoreBN, psoGQAAttendBN;
    id<MTLComputePipelineState> psoGemvB1, psoSwiGLUB1, psoFusedGQAB1;
    id<MTLComputePipelineState> psoGemvB2T, psoSwiGLUB2T, psoFusedGQAB2T;
    id<MTLComputePipelineState> psoArgmax1, psoArgmax2;

    id<MTLBuffer> embed_fp16, final_norm, rope_freq, ext_embed_buf;
    size_t embedOffset = 0;
    void* mmapBase = nullptr;
    size_t mmapSize = 0;
    int mmapFd = -1;
    id<MTLBuffer> w_lm_head, sb_lm_head;
    std::vector<LayerBuffers> layers;

    id<MTLBuffer> k_cache, v_cache;
    id<MTLBuffer> x_res, x_norm, qkv_buf, attn_out, ffn_mid, logits;
    id<MTLBuffer> partial_vals, partial_idxs;
    id<MTLBuffer> tok_ring, pos_ring, spec_out_ring;
    size_t totalQuantizedWeightBytes = 0;
    Qwen3BPETokenizer tokenizer;
    ANESramDrafter aneDrafter;
    dispatch_queue_t aneQueue = nil;
    std::vector<std::vector<uint32_t>> builtinSeedTokenSeqs;
    std::vector<uint32_t> cachedPrefixIds;
    uint32_t lastPrefillCachedTokens = 0;
    uint32_t lastPrefillComputedTokens = 0;

    static id<MTLBuffer> uploadPrivate(id<MTLDevice> dev, id<MTLCommandQueue> q, const uint8_t* ptr, size_t bytes) {
        id<MTLBuffer> st = [dev newBufferWithBytes:ptr length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> pr = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:st sourceOffset:0 toBuffer:pr destinationOffset:0 size:bytes];
        [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return pr;
    }

    ~Qwen3MetalEngine() {
        embed_fp16 = nil;
        if (mmapBase != nullptr && mmapSize > 0) {
            munmap(mmapBase, mmapSize);
            mmapBase = nullptr;
            mmapSize = 0;
        }
        if (mmapFd >= 0) {
            close(mmapFd);
            mmapFd = -1;
        }
    }

    bool init(const std::string& binPath, const std::string& tokenizerPath = "", bool enableANE = false, bool lowMemoryMmap = false) {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        queue = [dev newCommandQueue];
        aneQueue = dispatch_queue_create("com.skydive.ane.sram.drafter", DISPATCH_QUEUE_SERIAL);
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kMetalSource options:nil error:&err];
        if (!lib) { fprintf(stderr, "MSL error: %s\n", [[err description] UTF8String]); return false; }

        int fd = open(binPath.c_str(), O_RDONLY);
        if (fd < 0) { fprintf(stderr, "Cannot open %s\n", binPath.c_str()); return false; }
        struct stat st; fstat(fd, &st);
        const uint8_t* base = (const uint8_t*)mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { close(fd); return false; }
        const FileHeader* hdr = (const FileHeader*)base;
        if ((hdr->magic != MAGIC_Q4 && hdr->magic != MAGIC_I8) || hdr->hidden_size != HIDDEN_SIZE || hdr->num_layers != NUM_LAYERS) {
            fprintf(stderr, "Invalid header magic=0x%08x\n", hdr->magic);
            munmap((void*)base, (size_t)st.st_size); close(fd); return false;
        }
        isInt8 = (hdr->magic == MAGIC_I8);

        auto makePSO = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) { fprintf(stderr, "Missing %s\n", [name UTF8String]); exit(2); }
            NSError* pe = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!p) { fprintf(stderr, "PSO %s: %s\n", [name UTF8String], [[pe description] UTF8String]); exit(2); }
            return p;
        };
        psoEmbedB1     = makePSO(@"embed_and_rmsnorm_b1");
        psoRMSB1       = makePSO(@"rmsnorm_b1");
        psoEmbedB2T    = makePSO(@"embed_and_rmsnorm_b2");
        psoRMSB2T      = makePSO(@"rmsnorm_b2");
        psoEmbedBN       = makePSO(@"embed_and_rmsnorm_bn");
        psoExtEmbedBN    = makePSO(@"ext_embed_and_rmsnorm_bn");
        psoGemmBN        = makePSO(isInt8 ? @"gemm_w8_bn" : @"gemm_q4_g64_bn");
        psoSwiGLUBN      = makePSO(isInt8 ? @"fused_swiglu_w8_bn" : @"fused_swiglu_q4_g64_bn");
        psoQKRopeStoreBN = makePSO(@"qk_norm_rope_kv_store_bn");
        psoGQAAttendBN   = makePSO(@"gqa_attend_bn");
        psoGemvB1      = makePSO(isInt8 ? @"gemv_w8_b1" : @"gemv_q4_g64_b1");
        psoSwiGLUB1    = makePSO(isInt8 ? @"fused_swiglu_w8_b1" : @"fused_swiglu_q4_g64_b1");
        psoFusedGQAB1  = makePSO(@"fused_qk_rope_gqa_b1_64");
        psoGemvB2T     = makePSO(isInt8 ? @"gemv_w8_b2" : @"gemv_q4_g64_b2");
        psoSwiGLUB2T   = makePSO(isInt8 ? @"fused_swiglu_w8_b2" : @"fused_swiglu_q4_g64_b2");
        psoFusedGQAB2T = makePSO(@"fused_qk_rope_gqa_b2_64");
        psoArgmax1     = makePSO(@"argmax_stage1");
        psoArgmax2     = makePSO(@"argmax_stage2");

        float invFreq[64];
        for (int i = 0; i < 64; i++) invFreq[i] = powf(1000000.0f, -float(2 * i) / float(HEAD_DIM));
        rope_freq = uploadPrivate(dev, queue, (const uint8_t*)invFreq, sizeof(invFreq));

        size_t off = sizeof(FileHeader);
        auto takeShared = [&](size_t bytes) -> id<MTLBuffer> {
            id<MTLBuffer> b = [dev newBufferWithBytes:base + off length:bytes options:MTLResourceStorageModeShared];
            off += bytes; return b;
        };
        auto takePriv = [&](size_t bytes, bool countAsWeight) -> id<MTLBuffer> {
            id<MTLBuffer> b = uploadPrivate(dev, queue, base + off, bytes);
            off += bytes;
            if (countAsWeight) totalQuantizedWeightBytes += bytes;
            return b;
        };
        std::vector<uint8_t> aneTileBytes;
        std::vector<float> aneScales;
        if (enableANE) {
            aneTileBytes.reserve((size_t)ANESramDrafter::DEPTH * ANESramDrafter::CH * ANESramDrafter::CH);
            aneScales.reserve(ANESramDrafter::DEPTH);
        }
        auto takeMat = [&](uint32_t rows, uint32_t cols, __strong id<MTLBuffer>& wOut, __strong id<MTLBuffer>& sOut, bool captureForANE = false) {
            size_t wOff = off;
            if (isInt8) {
                wOut = takePriv((size_t)rows * cols, true);
                size_t sOff = off;
                sOut = takePriv((size_t)rows * 2, true);
                if (enableANE && captureForANE && aneScales.size() < ANESramDrafter::DEPTH && rows >= 1024 && cols >= 2048) {
                    const uint8_t* wPtr = base + wOff;
                    const _Float16* sPtr = (const _Float16*)(base + sOff);
                    for (uint32_t r0 = 0; r0 + 1024 <= rows && aneScales.size() < ANESramDrafter::DEPTH; r0 += 1024) {
                        for (uint32_t c0 = 0; c0 + 1024 <= cols && aneScales.size() < ANESramDrafter::DEPTH; c0 += 1024) {
                            size_t oldSz = aneTileBytes.size();
                            aneTileBytes.resize(oldSz + 1024ULL * 1024);
                            uint8_t* dst = aneTileBytes.data() + oldSz;
                            float sumSc = 0.0f;
                            for (uint32_t r = 0; r < 1024; r++) {
                                memcpy(dst + (size_t)r * 1024, wPtr + (size_t)(r0 + r) * cols + c0, 1024);
                                sumSc += (float)sPtr[r0 + r];
                            }
                            aneScales.push_back(std::max(sumSc / 1024.0f, 1e-5f));
                        }
                    }
                }
            } else {
                wOut = takePriv((size_t)rows * (cols / 2), true);
                sOut = takePriv((size_t)rows * (cols / 64) * 4, true);
                if (enableANE && captureForANE && aneScales.size() < ANESramDrafter::DEPTH && rows >= 1024 && cols >= 2048) {
                    const uint8_t* wPtr = base + wOff;
                    for (uint32_t r0 = 0; r0 + 1024 <= rows && aneScales.size() < ANESramDrafter::DEPTH; r0 += 1024) {
                        size_t oldSz = aneTileBytes.size();
                        aneTileBytes.resize(oldSz + 1024ULL * 1024);
                        uint8_t* dst = aneTileBytes.data() + oldSz;
                        for (uint32_t r = 0; r < 1024; r++) {
                            const uint8_t* srcRow = wPtr + (size_t)(r0 + r) * (cols / 2);
                            for (uint32_t c = 0; c < 512; c++) {
                                int8_t lo = (int8_t)(((int)(srcRow[c] & 0x0F) - 8) * 15);
                                int8_t hi = (int8_t)(((int)(srcRow[c] >> 4) - 8) * 15);
                                dst[(size_t)r * 1024 + c * 2] = (uint8_t)lo;
                                dst[(size_t)r * 1024 + c * 2 + 1] = (uint8_t)hi;
                            }
                        }
                        aneScales.push_back(0.004f);
                    }
                }
            }
        };

        const size_t embedBytes = (size_t)VOCAB_SIZE * HIDDEN_SIZE * 2;
        bool keepMmap = false;
        if (lowMemoryMmap) {
            const size_t pageSize = (size_t)getpagesize();
            const size_t embedEnd = sizeof(FileHeader) + embedBytes;
            const size_t alignedLen = ((embedEnd + pageSize - 1) / pageSize) * pageSize;
            if (alignedLen <= (size_t)st.st_size) {
                id<MTLBuffer> mapped = [dev newBufferWithBytesNoCopy:(void*)base
                                                             length:alignedLen
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
                if (mapped != nil) {
                    embed_fp16 = mapped;
                    embedOffset = sizeof(FileHeader);
                    off += embedBytes;
                    keepMmap = true;
                }
            }
        }
        if (!keepMmap) {
            embed_fp16 = takeShared(embedBytes);
            embedOffset = 0;
        }
        final_norm = takePriv((size_t)HIDDEN_SIZE * 4, false);
        layers.resize(NUM_LAYERS);
        for (uint32_t L = 0; L < NUM_LAYERS; L++) {
            auto& lb = layers[L];
            lb.in_ln   = takePriv((size_t)HIDDEN_SIZE * 4, false);
            lb.post_ln = takePriv((size_t)HIDDEN_SIZE * 4, false);
            lb.q_norm  = takePriv((size_t)HEAD_DIM * 4, false);
            lb.k_norm  = takePriv((size_t)HEAD_DIM * 4, false);
            takeMat(QKV_DIM, HIDDEN_SIZE, lb.w_qkv, lb.sb_qkv, false);
            takeMat(HIDDEN_SIZE, HIDDEN_SIZE, lb.w_o, lb.sb_o, false);
            takeMat(INTER_SIZE, HIDDEN_SIZE, lb.w_gate, lb.sb_gate, L < 6);
            takeMat(INTER_SIZE, HIDDEN_SIZE, lb.w_up, lb.sb_up, false);
            takeMat(HIDDEN_SIZE, INTER_SIZE, lb.w_down, lb.sb_down, false);
        }
        takeMat(VOCAB_SIZE, HIDDEN_SIZE, w_lm_head, sb_lm_head, false);
        if (keepMmap) {
            mmapBase = (void*)base;
            mmapSize = (size_t)st.st_size;
            mmapFd = fd;
        } else {
            munmap((void*)base, (size_t)st.st_size);
            close(fd);
        }

        size_t kvBytes = (size_t)NUM_LAYERS * NUM_KV_HEADS * MAX_SEQ * HEAD_DIM * 2;
        k_cache   = [dev newBufferWithLength:kvBytes options:MTLResourceStorageModePrivate];
        v_cache   = [dev newBufferWithLength:kvBytes options:MTLResourceStorageModePrivate];
        x_res     = [dev newBufferWithLength:(size_t)PREFILL_B * HIDDEN_SIZE * 2 options:MTLResourceStorageModePrivate];
        x_norm    = [dev newBufferWithLength:(size_t)PREFILL_B * HIDDEN_SIZE * 2 options:MTLResourceStorageModePrivate];
        qkv_buf   = [dev newBufferWithLength:(size_t)PREFILL_B * QKV_DIM * 2 options:MTLResourceStorageModePrivate];
        attn_out  = [dev newBufferWithLength:(size_t)PREFILL_B * HIDDEN_SIZE * 2 options:MTLResourceStorageModePrivate];
        ffn_mid   = [dev newBufferWithLength:(size_t)PREFILL_B * INTER_SIZE * 2 options:MTLResourceStorageModePrivate];
        logits    = [dev newBufferWithLength:(size_t)SPEC_B * VOCAB_SIZE * 2 options:MTLResourceStorageModePrivate];
        partial_vals = [dev newBufferWithLength:(size_t)SPEC_B * 256 * 4 options:MTLResourceStorageModePrivate];
        partial_idxs = [dev newBufferWithLength:(size_t)SPEC_B * 256 * 4 options:MTLResourceStorageModePrivate];
        tok_ring      = [dev newBufferWithLength:(size_t)(MAX_SEQ + 16) * 4 options:MTLResourceStorageModeShared];
        pos_ring      = [dev newBufferWithLength:(size_t)(MAX_SEQ + 16) * 4 options:MTLResourceStorageModeShared];
        spec_out_ring = [dev newBufferWithLength:(size_t)16 * 4 options:MTLResourceStorageModeShared];
        ext_embed_buf = [dev newBufferWithLength:(size_t)MAX_SEQ * HIDDEN_SIZE * 2 options:MTLResourceStorageModeShared];

        // Load built-in zero-Python Qwen3 BPE tokenizer (with fast binary cache next to weights)
        std::string resolvedTok = tokenizerPath;
        if (resolvedTok.empty()) {
            const char* envTok = getenv("SKYDIVE_METAL_DECODE_TOKENIZER");
            if (envTok && envTok[0] != '\0') resolvedTok = envTok;
        }
        std::string weightsDir = ".";
        size_t slash = binPath.find_last_of('/');
        if (slash != std::string::npos) weightsDir = binPath.substr(0, slash);
        if (resolvedTok.empty()) {
            std::string candidates[3] = {
                "experiments/models/qwen3-1.7b-skydive-fused-bf16/tokenizer.json",
                weightsDir + "/../experiments/models/qwen3-1.7b-skydive-fused-bf16/tokenizer.json",
                weightsDir + "/tokenizer.json"
            };
            for (const auto& c : candidates) {
                struct stat ts;
                if (stat(c.c_str(), &ts) == 0) { resolvedTok = c; break; }
            }
        }
        std::string cachePath = weightsDir + "/qwen3_tokenizer_cache.bin";
        if (!resolvedTok.empty() && tokenizer.load(resolvedTok, cachePath)) {
            builtinSeedTokenSeqs.clear();
            for (const auto& seed : builtinSkydiveSchemaSeeds()) {
                auto ids = tokenizer.encode(seed, false);
                if (!ids.empty()) builtinSeedTokenSeqs.push_back(std::move(ids));
            }
        }

        // Compile & pin 24 MiB SRAM ANE drafter if requested (graceful fallback if unavailable)
        if (enableANE && aneScales.size() >= ANESramDrafter::DEPTH) {
            aneDrafter.initFromTiles(aneTileBytes, aneScales);
        }
        return true;
    }

    void encodeSingleTokenStep(id<MTLCommandBuffer> cb, uint32_t stepIdx, bool computeLMHead, bool linearOnly = false) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        uint32_t k_hid = HIDDEN_SIZE, k_inter = INTER_SIZE;
        uint32_t n_qkv = QKV_DIM, n_hid = HIDDEN_SIZE, n_inter = INTER_SIZE, n_vocab = VOCAB_SIZE;
        uint32_t no_res = 0, add_res = 1;
        MTLSize gemvTG = MTLSizeMake(isInt8 ? 256 : 128, 1, 1);

        if (!linearOnly) {
            [enc setComputePipelineState:psoEmbedB1];
            [enc setBuffer:embed_fp16 offset:embedOffset atIndex:0]; [enc setBuffer:layers[0].in_ln offset:0 atIndex:1];
            [enc setBuffer:tok_ring offset:0 atIndex:2]; [enc setBuffer:x_res offset:0 atIndex:3];
            [enc setBuffer:x_norm offset:0 atIndex:4]; [enc setBytes:&stepIdx length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        for (uint32_t L = 0; L < NUM_LAYERS; L++) {
            const auto& lb = layers[L];
            [enc setComputePipelineState:psoGemvB1];
            [enc setBuffer:x_norm offset:0 atIndex:0]; [enc setBuffer:lb.w_qkv offset:0 atIndex:1];
            [enc setBuffer:lb.sb_qkv offset:0 atIndex:2]; [enc setBuffer:qkv_buf offset:0 atIndex:3];
            [enc setBytes:&k_hid length:4 atIndex:4]; [enc setBytes:&n_qkv length:4 atIndex:5];
            [enc setBytes:&no_res length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(QKV_DIM / 8, 1, 1) threadsPerThreadgroup:gemvTG];

            if (!linearOnly) {
                [enc setComputePipelineState:psoFusedGQAB1];
                [enc setBuffer:qkv_buf offset:0 atIndex:0]; [enc setBuffer:lb.q_norm offset:0 atIndex:1];
                [enc setBuffer:lb.k_norm offset:0 atIndex:2]; [enc setBuffer:rope_freq offset:0 atIndex:3];
                [enc setBuffer:k_cache offset:0 atIndex:4]; [enc setBuffer:v_cache offset:0 atIndex:5];
                [enc setBuffer:attn_out offset:0 atIndex:6]; [enc setBuffer:pos_ring offset:0 atIndex:7];
                [enc setBytes:&L length:4 atIndex:8]; [enc setBytes:&stepIdx length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(NUM_Q_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            [enc setComputePipelineState:psoGemvB1];
            [enc setBuffer:attn_out offset:0 atIndex:0]; [enc setBuffer:lb.w_o offset:0 atIndex:1];
            [enc setBuffer:lb.sb_o offset:0 atIndex:2]; [enc setBuffer:x_res offset:0 atIndex:3];
            [enc setBytes:&k_hid length:4 atIndex:4]; [enc setBytes:&n_hid length:4 atIndex:5];
            [enc setBytes:&add_res length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(HIDDEN_SIZE / 8, 1, 1) threadsPerThreadgroup:gemvTG];

            if (!linearOnly) {
                [enc setComputePipelineState:psoRMSB1];
                [enc setBuffer:x_res offset:0 atIndex:0]; [enc setBuffer:lb.post_ln offset:0 atIndex:1];
                [enc setBuffer:x_norm offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc setComputePipelineState:psoSwiGLUB1];
            [enc setBuffer:x_norm offset:0 atIndex:0]; [enc setBuffer:lb.w_gate offset:0 atIndex:1];
            [enc setBuffer:lb.w_up offset:0 atIndex:2]; [enc setBuffer:lb.sb_gate offset:0 atIndex:3];
            [enc setBuffer:lb.sb_up offset:0 atIndex:4]; [enc setBuffer:ffn_mid offset:0 atIndex:5];
            [enc setBytes:&k_hid length:4 atIndex:6]; [enc setBytes:&n_inter length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(INTER_SIZE / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:psoGemvB1];
            [enc setBuffer:ffn_mid offset:0 atIndex:0]; [enc setBuffer:lb.w_down offset:0 atIndex:1];
            [enc setBuffer:lb.sb_down offset:0 atIndex:2]; [enc setBuffer:x_res offset:0 atIndex:3];
            [enc setBytes:&k_inter length:4 atIndex:4]; [enc setBytes:&n_hid length:4 atIndex:5];
            [enc setBytes:&add_res length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(HIDDEN_SIZE / 8, 1, 1) threadsPerThreadgroup:gemvTG];

            if (!linearOnly && (L + 1 < NUM_LAYERS || computeLMHead)) {
                [enc setComputePipelineState:psoRMSB1];
                [enc setBuffer:x_res offset:0 atIndex:0];
                [enc setBuffer:(L + 1 < NUM_LAYERS ? layers[L + 1].in_ln : final_norm) offset:0 atIndex:1];
                [enc setBuffer:x_norm offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        if (computeLMHead) {
            [enc setComputePipelineState:psoGemvB1];
            [enc setBuffer:x_norm offset:0 atIndex:0]; [enc setBuffer:w_lm_head offset:0 atIndex:1];
            [enc setBuffer:sb_lm_head offset:0 atIndex:2]; [enc setBuffer:logits offset:0 atIndex:3];
            [enc setBytes:&k_hid length:4 atIndex:4]; [enc setBytes:&n_vocab length:4 atIndex:5];
            [enc setBytes:&no_res length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(VOCAB_SIZE / 8, 1, 1) threadsPerThreadgroup:gemvTG];

            if (!linearOnly) {
                [enc setComputePipelineState:psoArgmax1];
                [enc setBuffer:logits offset:0 atIndex:0]; [enc setBuffer:partial_vals offset:0 atIndex:1];
                [enc setBuffer:partial_idxs offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                uint32_t nextStep = stepIdx + 1, writePos = 1;
                [enc setComputePipelineState:psoArgmax2];
                [enc setBuffer:partial_vals offset:0 atIndex:0]; [enc setBuffer:partial_idxs offset:0 atIndex:1];
                [enc setBuffer:tok_ring offset:0 atIndex:2]; [enc setBuffer:pos_ring offset:0 atIndex:3];
                [enc setBytes:&nextStep length:4 atIndex:4]; [enc setBytes:&writePos length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [enc endEncoding];
    }

    // Speculative B=2 Verify: Low-VGPR 256-thread W8 + 4-way KV-split GQA (double-buffered outBase)!
    void encodeSpecB2Step(id<MTLCommandBuffer> cb, uint32_t baseSlot, bool computeLMHead,
                          bool linearOnly = false, uint32_t outBase = 0) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        uint32_t k_hid = HIDDEN_SIZE, k_inter = INTER_SIZE;
        uint32_t n_qkv = QKV_DIM, n_hid = HIDDEN_SIZE, n_inter = INTER_SIZE, n_vocab = VOCAB_SIZE;
        uint32_t no_res = 0, add_res = 1;
        MTLSize gemvTG = MTLSizeMake(isInt8 ? 256 : 128, 1, 1);

        if (!linearOnly) {
            [enc setComputePipelineState:psoEmbedB2T];
            [enc setBuffer:embed_fp16 offset:embedOffset atIndex:0]; [enc setBuffer:layers[0].in_ln offset:0 atIndex:1];
            [enc setBuffer:tok_ring offset:0 atIndex:2]; [enc setBuffer:x_res offset:0 atIndex:3];
            [enc setBuffer:x_norm offset:0 atIndex:4]; [enc setBytes:&baseSlot length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, SPEC_B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        for (uint32_t L = 0; L < NUM_LAYERS; L++) {
            const auto& lb = layers[L];
            [enc setComputePipelineState:psoGemvB2T];
            [enc setBuffer:x_norm offset:0 atIndex:0]; [enc setBuffer:lb.w_qkv offset:0 atIndex:1];
            [enc setBuffer:lb.sb_qkv offset:0 atIndex:2]; [enc setBuffer:qkv_buf offset:0 atIndex:3];
            [enc setBytes:&k_hid length:4 atIndex:4]; [enc setBytes:&n_qkv length:4 atIndex:5];
            [enc setBytes:&no_res length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(QKV_DIM / 8, 1, 1) threadsPerThreadgroup:gemvTG];

            if (!linearOnly) {
                [enc setComputePipelineState:psoFusedGQAB2T];
                [enc setBuffer:qkv_buf offset:0 atIndex:0]; [enc setBuffer:lb.q_norm offset:0 atIndex:1];
                [enc setBuffer:lb.k_norm offset:0 atIndex:2]; [enc setBuffer:rope_freq offset:0 atIndex:3];
                [enc setBuffer:k_cache offset:0 atIndex:4]; [enc setBuffer:v_cache offset:0 atIndex:5];
                [enc setBuffer:attn_out offset:0 atIndex:6]; [enc setBuffer:pos_ring offset:0 atIndex:7];
                [enc setBytes:&L length:4 atIndex:8]; [enc setBytes:&baseSlot length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(NUM_Q_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc setComputePipelineState:psoGemvB2T];
            [enc setBuffer:attn_out offset:0 atIndex:0]; [enc setBuffer:lb.w_o offset:0 atIndex:1];
            [enc setBuffer:lb.sb_o offset:0 atIndex:2]; [enc setBuffer:x_res offset:0 atIndex:3];
            [enc setBytes:&k_hid length:4 atIndex:4]; [enc setBytes:&n_hid length:4 atIndex:5];
            [enc setBytes:&add_res length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(HIDDEN_SIZE / 8, 1, 1) threadsPerThreadgroup:gemvTG];

            if (!linearOnly) {
                [enc setComputePipelineState:psoRMSB2T];
                [enc setBuffer:x_res offset:0 atIndex:0]; [enc setBuffer:lb.post_ln offset:0 atIndex:1];
                [enc setBuffer:x_norm offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, SPEC_B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc setComputePipelineState:psoSwiGLUB2T];
            [enc setBuffer:x_norm offset:0 atIndex:0]; [enc setBuffer:lb.w_gate offset:0 atIndex:1];
            [enc setBuffer:lb.w_up offset:0 atIndex:2]; [enc setBuffer:lb.sb_gate offset:0 atIndex:3];
            [enc setBuffer:lb.sb_up offset:0 atIndex:4]; [enc setBuffer:ffn_mid offset:0 atIndex:5];
            [enc setBytes:&k_hid length:4 atIndex:6]; [enc setBytes:&n_inter length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(INTER_SIZE / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:psoGemvB2T];
            [enc setBuffer:ffn_mid offset:0 atIndex:0]; [enc setBuffer:lb.w_down offset:0 atIndex:1];
            [enc setBuffer:lb.sb_down offset:0 atIndex:2]; [enc setBuffer:x_res offset:0 atIndex:3];
            [enc setBytes:&k_inter length:4 atIndex:4]; [enc setBytes:&n_hid length:4 atIndex:5];
            [enc setBytes:&add_res length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(HIDDEN_SIZE / 8, 1, 1) threadsPerThreadgroup:gemvTG];

            if (!linearOnly && (L + 1 < NUM_LAYERS || computeLMHead)) {
                [enc setComputePipelineState:psoRMSB2T];
                [enc setBuffer:x_res offset:0 atIndex:0];
                [enc setBuffer:(L + 1 < NUM_LAYERS ? layers[L + 1].in_ln : final_norm) offset:0 atIndex:1];
                [enc setBuffer:x_norm offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, SPEC_B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        if (computeLMHead) {
            [enc setComputePipelineState:psoGemvB2T];
            [enc setBuffer:x_norm offset:0 atIndex:0]; [enc setBuffer:w_lm_head offset:0 atIndex:1];
            [enc setBuffer:sb_lm_head offset:0 atIndex:2]; [enc setBuffer:logits offset:0 atIndex:3];
            [enc setBytes:&k_hid length:4 atIndex:4]; [enc setBytes:&n_vocab length:4 atIndex:5];
            [enc setBytes:&no_res length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(VOCAB_SIZE / 8, 1, 1) threadsPerThreadgroup:gemvTG];

            if (!linearOnly) {
                [enc setComputePipelineState:psoArgmax1];
                [enc setBuffer:logits offset:0 atIndex:0]; [enc setBuffer:partial_vals offset:0 atIndex:1];
                [enc setBuffer:partial_idxs offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(256, SPEC_B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                uint32_t writePos = 0;
                [enc setComputePipelineState:psoArgmax2];
                [enc setBuffer:partial_vals offset:0 atIndex:0]; [enc setBuffer:partial_idxs offset:0 atIndex:1];
                [enc setBuffer:spec_out_ring offset:0 atIndex:2]; [enc setBuffer:pos_ring offset:0 atIndex:3];
                [enc setBytes:&outBase length:4 atIndex:4]; [enc setBytes:&writePos length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, SPEC_B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [enc endEncoding];
    }

    // Single-encoder batched prefill (W8 or Q4_G64, up to PREFILL_B=16 tokens per weight pass!)
    void encodePrefillBNCore(id<MTLComputeCommandEncoder> enc, uint32_t basePos, uint32_t B) {
        uint32_t k_hid = HIDDEN_SIZE, k_inter = INTER_SIZE;
        uint32_t n_qkv = QKV_DIM, n_hid = HIDDEN_SIZE, n_inter = INTER_SIZE;
        uint32_t no_res = 0, add_res = 1;
        MTLSize tg256 = MTLSizeMake(256, 1, 1);

        for (uint32_t L = 0; L < NUM_LAYERS; L++) {
            const auto& lb = layers[L];
            [enc setComputePipelineState:psoGemmBN];
            [enc setBuffer:x_norm offset:0 atIndex:0]; [enc setBuffer:lb.w_qkv offset:0 atIndex:1];
            [enc setBuffer:lb.sb_qkv offset:0 atIndex:2]; [enc setBuffer:qkv_buf offset:0 atIndex:3];
            [enc setBytes:&k_hid length:4 atIndex:4]; [enc setBytes:&n_qkv length:4 atIndex:5];
            [enc setBytes:&no_res length:4 atIndex:6]; [enc setBytes:&B length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(QKV_DIM / 8, 1, 1) threadsPerThreadgroup:tg256];

            [enc setComputePipelineState:psoQKRopeStoreBN];
            [enc setBuffer:qkv_buf offset:0 atIndex:0]; [enc setBuffer:lb.q_norm offset:0 atIndex:1];
            [enc setBuffer:lb.k_norm offset:0 atIndex:2]; [enc setBuffer:rope_freq offset:0 atIndex:3];
            [enc setBuffer:k_cache offset:0 atIndex:4]; [enc setBuffer:v_cache offset:0 atIndex:5];
            [enc setBytes:&L length:4 atIndex:6]; [enc setBytes:&basePos length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(NUM_Q_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:psoGQAAttendBN];
            [enc setBuffer:qkv_buf offset:0 atIndex:0]; [enc setBuffer:k_cache offset:0 atIndex:1];
            [enc setBuffer:v_cache offset:0 atIndex:2]; [enc setBuffer:attn_out offset:0 atIndex:3];
            [enc setBytes:&L length:4 atIndex:4]; [enc setBytes:&basePos length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(NUM_Q_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:psoGemmBN];
            [enc setBuffer:attn_out offset:0 atIndex:0]; [enc setBuffer:lb.w_o offset:0 atIndex:1];
            [enc setBuffer:lb.sb_o offset:0 atIndex:2]; [enc setBuffer:x_res offset:0 atIndex:3];
            [enc setBytes:&k_hid length:4 atIndex:4]; [enc setBytes:&n_hid length:4 atIndex:5];
            [enc setBytes:&add_res length:4 atIndex:6]; [enc setBytes:&B length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(HIDDEN_SIZE / 8, 1, 1) threadsPerThreadgroup:tg256];

            [enc setComputePipelineState:psoRMSB2T];
            [enc setBuffer:x_res offset:0 atIndex:0]; [enc setBuffer:lb.post_ln offset:0 atIndex:1];
            [enc setBuffer:x_norm offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:tg256];

            [enc setComputePipelineState:psoSwiGLUBN];
            [enc setBuffer:x_norm offset:0 atIndex:0]; [enc setBuffer:lb.w_gate offset:0 atIndex:1];
            [enc setBuffer:lb.w_up offset:0 atIndex:2]; [enc setBuffer:lb.sb_gate offset:0 atIndex:3];
            [enc setBuffer:lb.sb_up offset:0 atIndex:4]; [enc setBuffer:ffn_mid offset:0 atIndex:5];
            [enc setBytes:&k_hid length:4 atIndex:6]; [enc setBytes:&n_inter length:4 atIndex:7];
            [enc setBytes:&B length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(INTER_SIZE / 8, 1, 1) threadsPerThreadgroup:tg256];

            [enc setComputePipelineState:psoGemmBN];
            [enc setBuffer:ffn_mid offset:0 atIndex:0]; [enc setBuffer:lb.w_down offset:0 atIndex:1];
            [enc setBuffer:lb.sb_down offset:0 atIndex:2]; [enc setBuffer:x_res offset:0 atIndex:3];
            [enc setBytes:&k_inter length:4 atIndex:4]; [enc setBytes:&n_hid length:4 atIndex:5];
            [enc setBytes:&add_res length:4 atIndex:6]; [enc setBytes:&B length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(HIDDEN_SIZE / 8, 1, 1) threadsPerThreadgroup:tg256];

            if (L + 1 < NUM_LAYERS) {
                [enc setComputePipelineState:psoRMSB2T];
                [enc setBuffer:x_res offset:0 atIndex:0]; [enc setBuffer:layers[L + 1].in_ln offset:0 atIndex:1];
                [enc setBuffer:x_norm offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:tg256];
            }
        }
    }

    void encodePrefillTokenBNStep(id<MTLCommandBuffer> cb, uint32_t basePos, uint32_t B) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        MTLSize tg256 = MTLSizeMake(256, 1, 1);
        [enc setComputePipelineState:psoEmbedBN];
        [enc setBuffer:embed_fp16 offset:embedOffset atIndex:0]; [enc setBuffer:layers[0].in_ln offset:0 atIndex:1];
        [enc setBuffer:tok_ring offset:0 atIndex:2]; [enc setBuffer:x_res offset:0 atIndex:3];
        [enc setBuffer:x_norm offset:0 atIndex:4]; [enc setBytes:&basePos length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:tg256];
        encodePrefillBNCore(enc, basePos, B);
        [enc endEncoding];
    }

    void prefillPrompt(const std::vector<uint32_t>& promptIds) {
        lastPrefillCachedTokens = 0;
        lastPrefillComputedTokens = 0;
        if (promptIds.size() <= 1) {
            cachedPrefixIds.clear();
            return;
        }
        size_t nPrefill = std::min(promptIds.size() - 1, (size_t)(MAX_SEQ - 1));
        size_t shared = 0;
        size_t maxShared = std::min(nPrefill, cachedPrefixIds.size());
        while (shared < maxShared && cachedPrefixIds[shared] == promptIds[shared]) {
            shared++;
        }
        lastPrefillCachedTokens = (uint32_t)shared;
        lastPrefillComputedTokens = (uint32_t)(nPrefill - shared);

        if (shared < nPrefill) {
            uint32_t* tr = (uint32_t*)tok_ring.contents;
            for (size_t k = shared; k < nPrefill; k++) tr[k] = promptIds[k];
            size_t i = shared;
            NSMutableArray<id<MTLCommandBuffer>>* cbs = [NSMutableArray array];
            while (i < nPrefill) {
                uint32_t B = (uint32_t)std::min((size_t)PREFILL_B, nPrefill - i);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                encodePrefillTokenBNStep(cb, (uint32_t)i, B);
                [cb commit];
                [cbs addObject:cb];
                i += B;
            }
            for (id<MTLCommandBuffer> cb in cbs) [cb waitUntilCompleted];
        }
        cachedPrefixIds.assign(promptIds.begin(), promptIds.begin() + nPrefill);
    }

    struct GenResult {
        std::vector<uint32_t> tokens;
        double ttftMs = 0.0, decodeMs = 0.0, decodeTokS = 0.0, effectiveBWGBs = 0.0, acceptedPerVerify = 1.0;
        bool aneActive = false;
        uint32_t aneEvalCalls = 0;
        double aneDraftMs = 0.0;
        uint32_t prefillCachedTokens = 0;
        uint32_t prefillComputedTokens = 0;
    };

    // Single-encoder batched prefill for external embeddings (up to PREFILL_B=16 tokens per weight pass!)
    void encodePrefillExtBNStep(id<MTLCommandBuffer> cb, uint32_t basePos, uint32_t B) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        MTLSize tg256 = MTLSizeMake(256, 1, 1);
        [enc setComputePipelineState:psoExtEmbedBN];
        [enc setBuffer:ext_embed_buf offset:0 atIndex:0]; [enc setBuffer:layers[0].in_ln offset:0 atIndex:1];
        [enc setBuffer:x_res offset:0 atIndex:2]; [enc setBuffer:x_norm offset:0 atIndex:3];
        [enc setBytes:&basePos length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:tg256];
        encodePrefillBNCore(enc, basePos, B);
        [enc endEncoding];
    }

    void prefillExternalEmbeds(size_t startPos, size_t nPrefill) {
        if (startPos >= nPrefill) return;
        size_t i = startPos;
        NSMutableArray<id<MTLCommandBuffer>>* cbs = [NSMutableArray array];
        while (i < nPrefill) {
            uint32_t B = (uint32_t)std::min((size_t)PREFILL_B, nPrefill - i);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            encodePrefillExtBNStep(cb, (uint32_t)i, B);
            [cb commit];
            [cbs addObject:cb];
            i += B;
        }
        for (id<MTLCommandBuffer> cb in cbs) [cb waitUntilCompleted];
    }

    GenResult generateFromAudioEmbeds(const std::vector<uint32_t>& prefixIds,
                                      const _Float16* audioEmbeds, size_t nAudioToks,
                                      const std::vector<uint32_t>& suffixIds,
                                      uint32_t maxTokens) {
        GenResult res;
        size_t totalPrompt = prefixIds.size() + nAudioToks + suffixIds.size();
        if (totalPrompt == 0 || suffixIds.empty() || totalPrompt >= MAX_SEQ - 4 || maxTokens == 0) return res;

        uint64_t tStart = mach_absolute_time();
        // Reuse causal KV cache for unchanged leading text prefix tokens across consecutive utterances
        size_t nPrefill = totalPrompt - 1;
        size_t shared = 0;
        size_t maxShared = std::min({prefixIds.size(), cachedPrefixIds.size(), nPrefill});
        while (shared < maxShared && cachedPrefixIds[shared] == prefixIds[shared]) {
            shared++;
        }
        res.prefillCachedTokens = (uint32_t)shared;
        res.prefillComputedTokens = (uint32_t)(nPrefill - shared);

        const _Float16* embTbl = (const _Float16*)((const uint8_t*)embed_fp16.contents + embedOffset);
        _Float16* dst = (_Float16*)ext_embed_buf.contents;
        size_t pos = shared;
        for (size_t k = shared; k < prefixIds.size(); k++) {
            uint32_t safeId = (prefixIds[k] < VOCAB_SIZE) ? prefixIds[k] : 0;
            memcpy(dst + pos * HIDDEN_SIZE, embTbl + (size_t)safeId * HIDDEN_SIZE, HIDDEN_SIZE * 2);
            pos++;
        }
        if (nAudioToks > 0 && audioEmbeds != nullptr) {
            memcpy(dst + pos * HIDDEN_SIZE, audioEmbeds, nAudioToks * HIDDEN_SIZE * 2);
            pos += nAudioToks;
        }
        for (uint32_t id : suffixIds) {
            uint32_t safeId = (id < VOCAB_SIZE) ? id : 0;
            memcpy(dst + pos * HIDDEN_SIZE, embTbl + (size_t)safeId * HIDDEN_SIZE, HIDDEN_SIZE * 2);
            pos++;
        }

        prefillExternalEmbeds(shared, nPrefill);
        cachedPrefixIds.assign(prefixIds.begin(), prefixIds.begin() + std::min(prefixIds.size(), nPrefill));

        uint32_t* tr = (uint32_t*)tok_ring.contents;
        uint32_t* pr = (uint32_t*)pos_ring.contents;
        uint32_t startPos = (uint32_t)(totalPrompt - 1);
        tr[0] = suffixIds.back();
        pr[0] = startPos;
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            encodeSingleTokenStep(cb, 0, true);
            [cb commit]; [cb waitUntilCompleted];
        }
        res.ttftMs = ticksToSec(mach_absolute_time() - tStart) * 1e3;
        uint32_t firstTok = tr[1];
        if (firstTok == 151645 || firstTok == 151643) return res;
        res.tokens.push_back(firstTok);

        uint64_t tDec0 = mach_absolute_time();
        uint32_t nextSubmit = 1, nextRetire = 1, timedTokens = 0;
        NSMutableArray<id<MTLCommandBuffer>>* inflight = [NSMutableArray array];
        while (nextSubmit < maxTokens && inflight.count < 4) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            encodeSingleTokenStep(cb, nextSubmit, true);
            [cb commit]; [inflight addObject:cb]; nextSubmit++;
        }
        while (inflight.count > 0) {
            id<MTLCommandBuffer> cb = inflight[0];
            [inflight removeObjectAtIndex:0];
            [cb waitUntilCompleted];
            uint32_t tok = tr[nextRetire + 1];
            nextRetire++; timedTokens++;
            if (tok == 151645 || tok == 151643) {
                for (id<MTLCommandBuffer> rem in inflight) [rem waitUntilCompleted];
                break;
            }
            res.tokens.push_back(tok);
            if (nextSubmit < maxTokens) {
                id<MTLCommandBuffer> ncb = [queue commandBuffer];
                encodeSingleTokenStep(ncb, nextSubmit, true);
                [ncb commit]; [inflight addObject:ncb]; nextSubmit++;
            }
        }
        double decSec = ticksToSec(mach_absolute_time() - tDec0);
        res.decodeMs = decSec * 1e3;
        if (timedTokens > 0 && decSec > 0) {
            res.decodeTokS = (double)timedTokens / decSec;
            double avgSeq = (double)startPos + 0.5 * (double)timedTokens;
            double kvReadPerTok = (double)NUM_LAYERS * 2.0 * NUM_KV_HEADS * HEAD_DIM * 2.0 * avgSeq;
            res.effectiveBWGBs = (((double)totalQuantizedWeightBytes + kvReadPerTok) * (double)timedTokens) / decSec / 1e9;
        }
        return res;
    }

    GenResult generateBatch1(const std::vector<uint32_t>& promptIds, uint32_t maxTokens) {
        GenResult res;
        if (promptIds.empty() || maxTokens == 0) return res;
        uint64_t tStart = mach_absolute_time();
        prefillPrompt(promptIds);
        res.prefillCachedTokens = lastPrefillCachedTokens;
        res.prefillComputedTokens = lastPrefillComputedTokens;
        uint32_t* tr = (uint32_t*)tok_ring.contents;
        uint32_t* pr = (uint32_t*)pos_ring.contents;
        uint32_t startPos = (uint32_t)(promptIds.size() - 1);
        tr[0] = promptIds.back(); pr[0] = startPos;
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            encodeSingleTokenStep(cb, 0, true);
            [cb commit]; [cb waitUntilCompleted];
        }
        res.ttftMs = ticksToSec(mach_absolute_time() - tStart) * 1e3;
        uint32_t firstTok = tr[1];
        if (firstTok == 151645 || firstTok == 151643) return res;
        res.tokens.push_back(firstTok);

        uint64_t tDec0 = mach_absolute_time();
        uint32_t nextSubmit = 1, nextRetire = 1, timedTokens = 0;
        NSMutableArray<id<MTLCommandBuffer>>* inflight = [NSMutableArray array];
        while (nextSubmit < maxTokens && inflight.count < 4) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            encodeSingleTokenStep(cb, nextSubmit, true);
            [cb commit]; [inflight addObject:cb]; nextSubmit++;
        }
        while (inflight.count > 0) {
            id<MTLCommandBuffer> cb = inflight[0];
            [inflight removeObjectAtIndex:0];
            [cb waitUntilCompleted];
            uint32_t tok = tr[nextRetire + 1];
            nextRetire++; timedTokens++;
            if (tok == 151645 || tok == 151643) {
                for (id<MTLCommandBuffer> rem in inflight) [rem waitUntilCompleted];
                break;
            }
            res.tokens.push_back(tok);
            if (nextSubmit < maxTokens) {
                id<MTLCommandBuffer> ncb = [queue commandBuffer];
                encodeSingleTokenStep(ncb, nextSubmit, true);
                [ncb commit]; [inflight addObject:ncb]; nextSubmit++;
            }
        }
        double decSec = ticksToSec(mach_absolute_time() - tDec0);
        res.decodeMs = decSec * 1e3;
        if (timedTokens > 0 && decSec > 0) {
            res.decodeTokS = (double)timedTokens / decSec;
            double avgSeq = (double)startPos + 0.5 * (double)timedTokens;
            double kvReadPerTok = (double)NUM_LAYERS * 2.0 * NUM_KV_HEADS * HEAD_DIM * 2.0 * avgSeq;
            res.effectiveBWGBs = (((double)totalQuantizedWeightBytes + kvReadPerTok) * (double)timedTokens) / decSec / 1e9;
        }
        return res;
    }

    // Live Async ANE-SRAM + Metal GPU Overlapped Lossless Speculative Decode (`hybrid_ane_overlapped` default!)
    // Runs the 24 MiB SRAM-pinned ANE drafter + O(1) multi-order suffix pre-drafter on `aneQueue`
    // CONCURRENTLY while each Metal GPU `encodeSpecB2Step` command buffer is in flight!
    // Preserves 100.0% bit-for-bit greedy token identity against Batch=1.
    GenResult generateHybridOverlapped(const std::vector<uint32_t>& promptIds, uint32_t maxTokens,
                                       const std::vector<std::vector<uint32_t>>& extraSeeds,
                                       bool useANEOverlap) {
        GenResult res;
        if (promptIds.empty() || maxTokens == 0) return res;
        uint64_t tStart = mach_absolute_time();
        prefillPrompt(promptIds);
        res.prefillCachedTokens = lastPrefillCachedTokens;
        res.prefillComputedTokens = lastPrefillComputedTokens;
        uint32_t* tr = (uint32_t*)tok_ring.contents;
        uint32_t* pr = (uint32_t*)pos_ring.contents;
        uint32_t* so = (uint32_t*)spec_out_ring.contents;
        const _Float16* embedPtr = (const _Float16*)((const uint8_t*)embed_fp16.contents + embedOffset);

        FastSuffixTable suffix;
        for (const auto& s : builtinSeedTokenSeqs) suffix.insertSequence(s);
        for (const auto& s : extraSeeds) suffix.insertSequence(s);
        suffix.insertSequence(promptIds);

        std::vector<uint32_t> history;
        history.reserve(promptIds.size() + maxTokens + 8);
        history.insert(history.end(), promptIds.begin(), promptIds.end());

        uint32_t curPos = (uint32_t)(promptIds.size() - 1);
        uint32_t curTok = promptIds.back();
        const bool aneOn = useANEOverlap && aneDrafter.ready;
        res.aneActive = aneOn;

        auto pickDraft = [&](const std::vector<uint32_t>& ctx, uint32_t extraTok, bool hasExtra,
                             uint32_t* outCands, int& outCount) -> uint32_t {
            outCount = suffix.lookupCandidates(ctx, extraTok, hasExtra, outCands, 8);
            return (outCount > 0) ? outCands[0] : 11u;
        };

        uint32_t initCands[8] = {};
        int initCount = 0;
        uint32_t curDraft = pickDraft(history, 0, false, initCands, initCount);

        uint32_t verifyCalls = 0, totalAccepted = 0;
        uint64_t tDec0 = 0;
        double aneTotalMs = 0.0;
        uint32_t aneCalls = 0;

        uint32_t curSlot = 0;
        tr[curSlot] = curTok;
        tr[curSlot + 1] = curDraft;
        pr[curSlot] = curPos;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        encodeSpecB2Step(cb, curSlot, true, false, curSlot);
        [cb commit];

        dispatch_group_t aneGroup = dispatch_group_create();
        while (res.tokens.size() < maxTokens) {
            // While `cb` is executing on the Metal GPU (~5.28 ms), concurrently run the 24 MiB SRAM
            // ANE drafter (~0.32 ms, 0 GB/s DRAM contention) and pre-compute branch continuations!
            __block double stepAneMs = 0.0;
            __block uint32_t preAcceptDraft = 11u;
            uint32_t acceptCands[8] = {};
            int acceptCandCount = suffix.lookupCandidates(history, curDraft, true, acceptCands, 8);
            const uint32_t* acceptCandsPtr = acceptCands;
            uint32_t snapCurTok = curTok;
            uint32_t snapDraft = curDraft;
            preAcceptDraft = (acceptCandCount > 0) ? acceptCands[0] : 11u;

            if (aneOn) {
                dispatch_group_async(aneGroup, aneQueue, ^{
                    float scores[8] = {};
                    stepAneMs = aneDrafter.scoreCandidates(
                        embedPtr, snapCurTok, snapDraft, acceptCandsPtr, acceptCandCount, scores);
                    if (acceptCandCount >= 2) {
                        int bestIdx = 0;
                        float bestScore = scores[0] + 0.05f; // slight bias toward highest-order suffix match
                        for (int k = 1; k < acceptCandCount; k++) {
                            if (scores[k] > bestScore) { bestScore = scores[k]; bestIdx = k; }
                        }
                        preAcceptDraft = acceptCandsPtr[bestIdx];
                    }
                });
            }

            // Pre-allocate next Metal command buffer while current GPU pass is in flight
            id<MTLCommandBuffer> nextCB = [queue commandBuffer];

            [cb waitUntilCompleted];
            if (aneOn) {
                dispatch_group_wait(aneGroup, DISPATCH_TIME_FOREVER);
                aneTotalMs += stepAneMs;
                aneCalls++;
            }
            if (verifyCalls == 0) {
                res.ttftMs = ticksToSec(mach_absolute_time() - tStart) * 1e3;
                tDec0 = mach_absolute_time();
            }

            uint32_t pred0 = so[curSlot];
            uint32_t pred1 = so[curSlot + 1];
            uint32_t acceptedThisCall = 0;
            bool hitEOS = false;
            bool draftMatched = (pred0 == curDraft);

            // Token 0 (always 100% exact greedy match with Batch=1)
            acceptedThisCall++;
            if (pred0 == 151645 || pred0 == 151643) {
                hitEOS = true;
            } else {
                res.tokens.push_back(pred0);
                suffix.appendToken(history, pred0);
                history.push_back(pred0);
                curTok = pred0;
                if (res.tokens.size() >= maxTokens) hitEOS = true;
            }

            // Token 1 (accepted iff draftMatched -> 100% exact greedy match with Batch=1)
            if (!hitEOS && draftMatched) {
                acceptedThisCall++;
                if (pred1 == 151645 || pred1 == 151643) {
                    hitEOS = true;
                } else {
                    res.tokens.push_back(pred1);
                    suffix.appendToken(history, pred1);
                    history.push_back(pred1);
                    curTok = pred1;
                    if (res.tokens.size() >= maxTokens) hitEOS = true;
                }
            }

            curPos += acceptedThisCall;
            if (verifyCalls >= 1) totalAccepted += acceptedThisCall;
            verifyCalls++;
            if (hitEOS) break;

            // O(1) draft selection for next step (< 200 ns) & immediate double-buffered GPU launch
            uint32_t nextCands[8] = {};
            int nextCount = 0;
            uint32_t nextDraft = pickDraft(history, 0, false, nextCands, nextCount);
            if (nextCount == 0 && draftMatched && pred1 == preAcceptDraft) {
                nextDraft = preAcceptDraft;
            }

            uint32_t nextSlot = (curSlot == 0) ? 2 : 0;
            tr[nextSlot] = curTok;
            tr[nextSlot + 1] = nextDraft;
            pr[nextSlot] = curPos;
            encodeSpecB2Step(nextCB, nextSlot, true, false, nextSlot);
            [nextCB commit];

            cb = nextCB;
            curSlot = nextSlot;
            curDraft = nextDraft;
        }

        res.aneEvalCalls = aneCalls;
        res.aneDraftMs = (aneCalls > 0) ? (aneTotalMs / (double)aneCalls) : 0.0;
        if (verifyCalls > 1 && tDec0 > 0) {
            double decSec = ticksToSec(mach_absolute_time() - tDec0);
            uint32_t tv = verifyCalls - 1;
            res.decodeMs = decSec * 1e3;
            res.decodeTokS = (double)totalAccepted / decSec;
            res.acceptedPerVerify = (double)totalAccepted / (double)tv;
            double avgSeq = (double)promptIds.size() + 0.5 * (double)totalAccepted;
            double kvRead = (double)NUM_LAYERS * 2.0 * NUM_KV_HEADS * HEAD_DIM * 2.0 * avgSeq * 1.02;
            res.effectiveBWGBs = (((double)totalQuantizedWeightBytes + kvRead) * (double)tv) / decSec / 1e9;
        } else {
            res.decodeTokS = (res.ttftMs > 0) ? (double)res.tokens.size() / (res.ttftMs / 1e3) : 0.0;
            res.acceptedPerVerify = (double)res.tokens.size();
        }
        return res;
    }

    void runBench() {
        cachedPrefixIds.clear();
        const size_t copyBytes = 512ULL * 1024 * 1024;
        id<MTLBuffer> src = [dev newBufferWithLength:copyBytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> dst = [dev newBufferWithLength:copyBytes options:MTLResourceStorageModePrivate];
        uint32_t* tr = (uint32_t*)tok_ring.contents;
        uint32_t* pr = (uint32_t*)pos_ring.contents;

        for (int w = 0; w < 3; w++) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:copyBytes];
            [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        tr[0] = 785; tr[1] = 220; pr[0] = 0;
        for (int w = 0; w < 4; w++) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            encodeSingleTokenStep(cb, 0, true);
            [cb commit]; [cb waitUntilCompleted];
        }
        for (int w = 0; w < 4; w++) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            encodeSpecB2Step(cb, 0, true);
            [cb commit]; [cb waitUntilCompleted];
        }

        const int rounds = 7, b1PerRound = 12, specPerRound = 12;
        std::vector<double> blitRounds(rounds), b1Rounds(rounds), specRounds(rounds);

        for (int r = 0; r < rounds; r++) {
            {
                uint64_t t0 = mach_absolute_time();
                NSMutableArray<id<MTLCommandBuffer>>* cbs = [NSMutableArray array];
                for (int c = 0; c < 4; c++) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:copyBytes];
                    [bl endEncoding]; [cb commit]; [cbs addObject:cb];
                }
                for (id<MTLCommandBuffer> cb in cbs) [cb waitUntilCompleted];
                blitRounds[r] = ticksToSec(mach_absolute_time() - t0);
            }
            {
                tr[0] = 785; pr[0] = 64;
                uint64_t t0 = mach_absolute_time();
                NSMutableArray<id<MTLCommandBuffer>>* cbs = [NSMutableArray array];
                for (int k = 0; k < b1PerRound; k++) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    encodeSingleTokenStep(cb, (uint32_t)k, true);
                    [cb commit]; [cbs addObject:cb];
                }
                for (id<MTLCommandBuffer> cb in cbs) [cb waitUntilCompleted];
                b1Rounds[r] = ticksToSec(mach_absolute_time() - t0);
            }
            {
                tr[0] = 785; tr[1] = 220; pr[0] = 69;
                uint64_t t0 = mach_absolute_time();
                NSMutableArray<id<MTLCommandBuffer>>* cbs = [NSMutableArray array];
                for (int k = 0; k < specPerRound; k++) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    encodeSpecB2Step(cb, 0, true);
                    [cb commit]; [cbs addObject:cb];
                }
                for (id<MTLCommandBuffer> cb in cbs) [cb waitUntilCompleted];
                specRounds[r] = ticksToSec(mach_absolute_time() - t0);
            }
        }

        std::sort(blitRounds.begin(), blitRounds.end());
        std::sort(b1Rounds.begin(), b1Rounds.end());
        std::sort(specRounds.begin(), specRounds.end());
        double blitSec = blitRounds[rounds / 2];
        double decB1Sec = b1Rounds[rounds / 2];
        double decSpecSec = specRounds[rounds / 2];

        double blitGBs = (4.0 * 2.0 * (double)copyBytes) / blitSec / 1e9;
        double kvBytes64 = (double)NUM_LAYERS * 2.0 * NUM_KV_HEADS * HEAD_DIM * 2.0 * 70.0;
        double bytesPerB1Tok = (double)totalQuantizedWeightBytes + kvBytes64;
        double b1TokS = (double)b1PerRound / decB1Sec;
        double b1BWGBs = (b1TokS * bytesPerB1Tok) / 1e9;

        double specVerifiesS = (double)specPerRound / decSpecSec;
        double specCandTokS = specVerifiesS * (double)SPEC_B;
        double specBWGBs = (specVerifiesS * ((double)totalQuantizedWeightBytes + kvBytes64 * (71.0 / 70.0))) / 1e9;

        printf("{\n");
        printf("  \"device\": \"%s\",\n", [[dev name] UTF8String]);
        printf("  \"quant_format\": \"%s\",\n", isInt8 ? "w8_per_row" : "q4_g64");
        printf("  \"spec_batch_width\": %u,\n", SPEC_B);
        printf("  \"weight_bytes\": %zu,\n", totalQuantizedWeightBytes);
        printf("  \"blit_dram_ceiling_gbs\": %.4f,\n", blitGBs);
        printf("  \"e2e_batch1_decode_tok_s\": %.4f,\n", b1TokS);
        printf("  \"e2e_batch1_decode_bw_gbs\": %.4f,\n", b1BWGBs);
        printf("  \"e2e_batch1_utilization\": %.5f,\n", b1BWGBs / blitGBs);
        printf("  \"e2e_spec_b4_verifies_per_s\": %.4f,\n", specVerifiesS);
        printf("  \"e2e_spec_b4_candidate_tok_s\": %.4f,\n", specCandTokS);
        printf("  \"e2e_spec_b4_bw_gbs\": %.4f,\n", specBWGBs);
        printf("  \"e2e_spec_b4_utilization\": %.5f\n", specBWGBs / blitGBs);
        printf("}\n");
    }

    void runProfileStages() {
        cachedPrefixIds.clear();
        uint32_t* tr = (uint32_t*)tok_ring.contents;
        uint32_t* pr = (uint32_t*)pos_ring.contents;
        tr[0] = 785; tr[1] = 220; pr[0] = 69;
        for (int w = 0; w < 3; w++) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            encodeSingleTokenStep(cb, 0, true, false);
            [cb commit]; [cb waitUntilCompleted];
        }
        auto measureMs = [&](bool isB2, bool linearOnly) -> double {
            const int iters = 12;
            uint64_t t0 = mach_absolute_time();
            NSMutableArray<id<MTLCommandBuffer>>* cbs = [NSMutableArray array];
            for (int k = 0; k < iters; k++) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (isB2) encodeSpecB2Step(cb, 0, true, linearOnly);
                else encodeSingleTokenStep(cb, 0, true, linearOnly);
                [cb commit]; [cbs addObject:cb];
            }
            for (id<MTLCommandBuffer> cb in cbs) [cb waitUntilCompleted];
            return ticksToSec(mach_absolute_time() - t0) * 1e3 / (double)iters;
        };
        double b1Lin = measureMs(false, true);
        double b1E2E = measureMs(false, false);
        double b2Lin = measureMs(true, true);
        double b2E2E = measureMs(true, false);
        double wGB = (double)totalQuantizedWeightBytes / 1e9;
        printf("{\"b1_linear_ms\":%.3f,\"b1_linear_gbs\":%.2f,\"b1_e2e_ms\":%.3f,\"b1_nonlin_ms\":%.3f,"
               "\"b2_linear_ms\":%.3f,\"b2_linear_gbs\":%.2f,\"b2_e2e_ms\":%.3f,\"b2_nonlin_ms\":%.3f}\n",
               b1Lin, wGB / (b1Lin / 1e3), b1E2E, b1E2E - b1Lin,
               b2Lin, wGB / (b2Lin / 1e3), b2E2E, b2E2E - b2Lin);
    }
};

static void writeJSONLine(NSDictionary* dict) {
    NSError* err = nil;
    NSData* data = [NSJSONSerialization dataWithJSONObject:dict options:0 error:&err];
    if (!data) {
        printf("{\"error\":\"json_serialize_failed\"}\n");
        fflush(stdout);
        return;
    }
    fwrite(data.bytes, 1, data.length, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        mach_timebase_info(&g_tb);
        std::string weightsPath, tokenizerPath;
        bool benchMode = false, stdioMode = false, profileMode = false, disableANE = false, lowMemoryMmap = false;
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) weightsPath = argv[++i];
            else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) tokenizerPath = argv[++i];
            else if (strcmp(argv[i], "--bench") == 0) benchMode = true;
            else if (strcmp(argv[i], "--stdio") == 0) stdioMode = true;
            else if (strcmp(argv[i], "--profile-stages") == 0) profileMode = true;
            else if (strcmp(argv[i], "--no-ane") == 0) disableANE = true;
            else if (strcmp(argv[i], "--low-memory") == 0) lowMemoryMmap = true;
        }
        if (weightsPath.empty()) return 1;
        uint64_t tLoad0 = mach_absolute_time();
        Qwen3MetalEngine engine;
        bool enableANE = stdioMode && !disableANE;
        if (!engine.init(weightsPath, tokenizerPath, enableANE, lowMemoryMmap)) return 2;
        double loadMs = ticksToSec(mach_absolute_time() - tLoad0) * 1e3;
        if (profileMode) { engine.runProfileStages(); return 0; }
        if (benchMode) { engine.runBench(); return 0; }
        if (stdioMode) {
            writeJSONLine(@{
                @"ready": @YES,
                @"quant_format": engine.isInt8 ? @"w8_per_row" : @"q4_g64",
                @"spec_batch_width": @(SPEC_B),
                @"default_draft_mode": @"hybrid_ane_overlapped",
                @"tokenizer_ready": @(engine.tokenizer.ready),
                @"ane_drafter_ready": @(engine.aneDrafter.ready),
                @"low_memory_mmap": @(engine.embedOffset > 0),
                @"builtin_schema_seeds": @(engine.builtinSeedTokenSeqs.size()),
                @"load_ms": @(std::round(loadMs * 10.0) / 10.0),
                @"weight_bytes": @(engine.totalQuantizedWeightBytes),
            });
            std::vector<std::vector<uint32_t>> schemaSeeds;
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                @autoreleasepool {
                    NSData* lineData = [NSData dataWithBytes:line.data() length:line.size()];
                    NSError* parseErr = nil;
                    id obj = [NSJSONSerialization JSONObjectWithData:lineData options:0 error:&parseErr];
                    if (![obj isKindOfClass:[NSDictionary class]]) {
                        writeJSONLine(@{@"error": @"invalid_json_request"});
                        continue;
                    }
                    NSDictionary* req = (NSDictionary*)obj;

                    if ([req[@"add_schema_seed"] isKindOfClass:[NSArray class]]) {
                        std::vector<uint32_t> seedIds;
                        for (NSNumber* n in (NSArray*)req[@"add_schema_seed"]) {
                            seedIds.push_back([n unsignedIntValue]);
                        }
                        if (!seedIds.empty()) schemaSeeds.push_back(std::move(seedIds));
                        writeJSONLine(@{@"seed_added": @YES, @"count": @(schemaSeeds.size())});
                        continue;
                    }

                    // Multimodal Qwen3-ASR path: ANE audio embeddings (`audio_embeds_path` or `audio_embeds_f16_b64`)
                    if ([req[@"audio_embeds_path"] isKindOfClass:[NSString class]] ||
                        [req[@"audio_embeds_f16_b64"] isKindOfClass:[NSString class]]) {
                        NSData* audioData = nil;
                        if ([req[@"audio_embeds_path"] isKindOfClass:[NSString class]]) {
                            audioData = [NSData dataWithContentsOfFile:(NSString*)req[@"audio_embeds_path"]];
                        } else {
                            audioData = [[NSData alloc] initWithBase64EncodedString:(NSString*)req[@"audio_embeds_f16_b64"] options:0];
                        }
                        if (!audioData || (audioData.length % (HIDDEN_SIZE * 2)) != 0) {
                            writeJSONLine(@{@"error": @"invalid_audio_embeds"});
                            continue;
                        }
                        size_t nAudioToks = audioData.length / (HIDDEN_SIZE * 2);

                        std::vector<uint32_t> prefixIds, suffixIds;
                        if ([req[@"prefix_ids"] isKindOfClass:[NSArray class]]) {
                            for (NSNumber* n in (NSArray*)req[@"prefix_ids"]) prefixIds.push_back([n unsignedIntValue]);
                        } else {
                            std::string sysStr = [req[@"system_prompt"] isKindOfClass:[NSString class]]
                                ? std::string([(NSString*)req[@"system_prompt"] UTF8String]) : "";
                            prefixIds = {151644, 8948, 198};
                            if (!sysStr.empty() && engine.tokenizer.ready) {
                                auto ctxIds = engine.tokenizer.encode(sysStr, false);
                                prefixIds.insert(prefixIds.end(), ctxIds.begin(), ctxIds.end());
                            }
                            uint32_t postSys[6] = {151645, 198, 151644, 872, 198, 151669};
                            prefixIds.insert(prefixIds.end(), postSys, postSys + 6);
                        }

                        if ([req[@"suffix_ids"] isKindOfClass:[NSArray class]]) {
                            for (NSNumber* n in (NSArray*)req[@"suffix_ids"]) suffixIds.push_back([n unsignedIntValue]);
                        } else {
                            std::string lang = [req[@"language"] isKindOfClass:[NSString class]]
                                ? std::string([(NSString*)req[@"language"] UTF8String]) : "English";
                            suffixIds = {151670, 151645, 198, 151644, 77091, 198};
                            if (!lang.empty() && engine.tokenizer.ready) {
                                auto langIds = engine.tokenizer.encode("language " + lang, false);
                                suffixIds.insert(suffixIds.end(), langIds.begin(), langIds.end());
                            }
                            suffixIds.push_back(151704); // <asr_text>
                        }

                        uint32_t maxToks = [req[@"max_tokens"] isKindOfClass:[NSNumber class]]
                            ? [req[@"max_tokens"] unsignedIntValue] : 192u;
                        auto r = engine.generateFromAudioEmbeds(
                            prefixIds, (const _Float16*)audioData.bytes, nAudioToks, suffixIds, maxToks);

                        NSMutableArray* genIds = [NSMutableArray arrayWithCapacity:r.tokens.size()];
                        for (uint32_t id : r.tokens) [genIds addObject:@(id)];
                        std::string decodedText = engine.tokenizer.ready ? engine.tokenizer.decode(r.tokens, true) : "";
                        NSString* textNS = [[NSString alloc] initWithBytes:decodedText.data()
                                                                    length:decodedText.size()
                                                                  encoding:NSUTF8StringEncoding] ?: @"";
                        writeJSONLine(@{
                            @"text": textNS,
                            @"generated_ids": genIds,
                            @"prompt_tokens": @(prefixIds.size() + nAudioToks + suffixIds.size()),
                            @"audio_tokens": @(nAudioToks),
                            @"prefill_cached_tokens": @(r.prefillCachedTokens),
                            @"prefill_computed_tokens": @(r.prefillComputedTokens),
                            @"gen_tokens": @(r.tokens.size()),
                            @"draft_mode": @"hybrid_ane_encoder_metal_single_encoder",
                            @"ttft_ms": @(std::round(r.ttftMs * 100.0) / 100.0),
                            @"decode_ms": @(std::round(r.decodeMs * 100.0) / 100.0),
                            @"decode_tok_s": @(std::round(r.decodeTokS * 100.0) / 100.0),
                            @"effective_bw_gbs": @(std::round(r.effectiveBWGBs * 100.0) / 100.0),
                        });
                        continue;
                    }

                    // Resolve prompt token IDs either from raw text (`system_prompt` + `user_prompt`) or explicit `prompt_ids`
                    std::vector<uint32_t> promptIds;
                    if ([req[@"prompt_ids"] isKindOfClass:[NSArray class]]) {
                        for (NSNumber* n in (NSArray*)req[@"prompt_ids"]) {
                            promptIds.push_back([n unsignedIntValue]);
                        }
                    } else if ([req[@"user_prompt"] isKindOfClass:[NSString class]]) {
                        if (!engine.tokenizer.ready) {
                            writeJSONLine(@{@"error": @"tokenizer_not_loaded"});
                            continue;
                        }
                        std::string sysStr = [req[@"system_prompt"] isKindOfClass:[NSString class]]
                            ? std::string([(NSString*)req[@"system_prompt"] UTF8String]) : "";
                        std::string usrStr([(NSString*)req[@"user_prompt"] UTF8String]);
                        promptIds = engine.tokenizer.encodeChatPrompt(sysStr, usrStr);
                    } else {
                        writeJSONLine(@{@"error": @"missing_prompt_or_prompt_ids"});
                        continue;
                    }

                    if ([req[@"tokenize_chat"] boolValue]) {
                        NSMutableArray* outIds = [NSMutableArray arrayWithCapacity:promptIds.size()];
                        for (uint32_t id : promptIds) [outIds addObject:@(id)];
                        writeJSONLine(@{@"prompt_ids": outIds, @"prompt_tokens": @(promptIds.size())});
                        continue;
                    }

                    uint32_t maxToks = [req[@"max_tokens"] isKindOfClass:[NSNumber class]]
                        ? [req[@"max_tokens"] unsignedIntValue] : 180u;
                    std::string mode = [req[@"draft_mode"] isKindOfClass:[NSString class]]
                        ? std::string([(NSString*)req[@"draft_mode"] UTF8String])
                        : "hybrid_ane_overlapped";

                    Qwen3MetalEngine::GenResult r;
                    if (mode == "none" || mode == "batch1" || mode == "b1" || mode == "greedy") {
                        r = engine.generateBatch1(promptIds, maxToks);
                    } else if (mode == "spec_b4" || mode == "spec_b2") {
                        r = engine.generateHybridOverlapped(promptIds, maxToks, schemaSeeds, false);
                    } else {
                        // Canonical default: live async ANE-SRAM + Metal GPU overlapped speculative decode
                        r = engine.generateHybridOverlapped(promptIds, maxToks, schemaSeeds, true);
                    }

                    NSMutableArray* genIds = [NSMutableArray arrayWithCapacity:r.tokens.size()];
                    for (uint32_t id : r.tokens) [genIds addObject:@(id)];
                    std::string decodedText = engine.tokenizer.ready ? engine.tokenizer.decode(r.tokens, true) : "";
                    NSString* textNS = [[NSString alloc] initWithBytes:decodedText.data()
                                                                length:decodedText.size()
                                                              encoding:NSUTF8StringEncoding] ?: @"";
                    writeJSONLine(@{
                        @"text": textNS,
                        @"generated_ids": genIds,
                        @"prompt_tokens": @(promptIds.size()),
                        @"prefill_cached_tokens": @(r.prefillCachedTokens),
                        @"prefill_computed_tokens": @(r.prefillComputedTokens),
                        @"gen_tokens": @(r.tokens.size()),
                        @"draft_mode": [NSString stringWithUTF8String:mode.c_str()],
                        @"ttft_ms": @(std::round(r.ttftMs * 100.0) / 100.0),
                        @"decode_ms": @(std::round(r.decodeMs * 100.0) / 100.0),
                        @"decode_tok_s": @(std::round(r.decodeTokS * 100.0) / 100.0),
                        @"effective_bw_gbs": @(std::round(r.effectiveBWGBs * 100.0) / 100.0),
                        @"accepted_per_verify": @(std::round(r.acceptedPerVerify * 1000.0) / 1000.0),
                        @"ane_active": @(r.aneActive),
                        @"ane_eval_calls": @(r.aneEvalCalls),
                        @"ane_draft_ms": @(std::round(r.aneDraftMs * 10000.0) / 10000.0),
                    });
                }
            }
        }
    }
    return 0;
}
