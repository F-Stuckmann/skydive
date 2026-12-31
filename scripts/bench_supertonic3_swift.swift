import CoreML
import Foundation

// Native Swift zero-copy `outputBackings` micro-benchmark comparing:
//   - Path A (`aufklarer/Supertonic-3-CoreML-FP16`, CPU_AND_NE)
//   - Path B+ (`path_b`, Pure-ANE V2, hoisted + unrolled 8-step, FP16 or W8, CPU_AND_NE)
// Eliminates Python/numpy/coremltools wrapper overhead to reflect real Skydive app latency.
//
// Usage:
//   bench_supertonic3_swift --mode <path_a|path_b_unroll8|path_b_unroll8_w8> [--bench-root <dir>] [--warmup 3] [--iters 10] [--bucket t64_l64|t128_l128]

struct BenchResult: Codable {
    let mode: String
    let bucket: String
    let durationS: Double
    let dpMedianMs: Double
    let teMedianMs: Double
    let condMedianMs: Double
    let veMedianMs: Double
    let voMedianMs: Double
    let totalMedianMs: Double
    let totalP95Ms: Double
    let rtfx: Double
}

func nowMs() -> Double {
    Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000.0
}

func median(_ xs: [Double]) -> Double {
    let s = xs.sorted()
    guard !s.isEmpty else { return 0 }
    let m = s.count / 2
    return s.count % 2 == 0 ? 0.5 * (s[m - 1] + s[m]) : s[m]
}

func p95(_ xs: [Double]) -> Double {
    let s = xs.sorted()
    guard !s.isEmpty else { return 0 }
    let idx = min(s.count - 1, Int(Double(s.count - 1) * 0.95))
    return s[idx]
}

func makeArray(_ shape: [Int], _ dataType: MLMultiArrayDataType) throws -> MLMultiArray {
    try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: dataType)
}

@available(macOS 15.0, *)
func loadModel(_ path: String, functionName: String? = nil, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws -> MLModel {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = computeUnits
    if let fn = functionName {
        cfg.functionName = fn
    }
    return try MLModel(contentsOf: URL(fileURLWithPath: path), configuration: cfg)
}

@available(macOS 15.0, *)
func runPathA(root: String, warmup: Int, iters: Int, latLen: Int) throws -> BenchResult {
    let d = "\(root)/path_a_fp16_compiled"
    let dp = try loadModel("\(d)/DurationPredictor.mlmodelc")
    let te = try loadModel("\(d)/TextEncoder.mlmodelc")
    let ve = try loadModel("\(d)/VectorEstimator.mlmodelc")
    let vo = try loadModel("\(d)/Vocoder.mlmodelc")

    let tids = try makeArray([1, 128], .int32)
    let tmask = try makeArray([1, 1, 128], .float32)
    let sdp = try makeArray([1, 8, 16], .float32)
    let sttl = try makeArray([1, 50, 256], .float32)
    let z0 = try makeArray([1, 144, latLen], .float32)
    let lmask = try makeArray([1, 1, latLen], .float32)
    let totalStep = try makeArray([1], .float32); totalStep[0] = 8.0
    let steps = try (0..<8).map { i -> MLMultiArray in let a = try makeArray([1], .float32); a[0] = NSNumber(value: Float(i)); return a }
    let teBuf = try makeArray([1, 256, 128], .float32)
    let veBufA = try makeArray([1, 144, latLen], .float32)
    let veBufB = try makeArray([1, 144, latLen], .float32)
    let wavBuf = try makeArray([1, latLen * 3072], .float32)

    let dpIn = try MLDictionaryFeatureProvider(dictionary: ["text_ids": tids, "style_dp": sdp, "text_mask": tmask])
    let teIn = try MLDictionaryFeatureProvider(dictionary: ["text_ids": tids, "style_ttl": sttl, "text_mask": tmask])
    let teOpts = MLPredictionOptions(); teOpts.outputBackings = ["text_emb": teBuf]
    let voOpts = MLPredictionOptions(); voOpts.outputBackings = ["wav": wavBuf]

    var dps = [Double](), tes = [Double](), ves = [Double](), vos = [Double](), tots = [Double]()
    for i in 0..<(warmup + iters) {
        let t0 = nowMs()
        _ = try dp.prediction(from: dpIn)
        let t1 = nowMs()
        _ = try te.prediction(from: teIn, options: teOpts)
        let t2 = nowMs()
        var cur = z0
        for s in 0..<8 {
            let outBuf = (s % 2 == 0) ? veBufA : veBufB
            let veIn = try MLDictionaryFeatureProvider(dictionary: [
                "noisy_latent": cur, "text_emb": teBuf, "style_ttl": sttl,
                "latent_mask": lmask, "text_mask": tmask,
                "current_step": steps[s], "total_step": totalStep,
            ])
            let vo = MLPredictionOptions(); vo.outputBackings = ["denoised_latent": outBuf]
            _ = try ve.prediction(from: veIn, options: vo)
            cur = outBuf
        }
        let t3 = nowMs()
        let voIn = try MLDictionaryFeatureProvider(dictionary: ["latent": cur])
        _ = try vo.prediction(from: voIn, options: voOpts)
        let t4 = nowMs()
        if i >= warmup {
            dps.append(t1 - t0); tes.append(t2 - t1); ves.append(t3 - t2); vos.append(t4 - t3); tots.append(t4 - t0)
        }
    }
    let durS = Double(latLen * 3072) / 44100.0
    let med = median(tots)
    return BenchResult(mode: "path_a_swift", bucket: "t128_l\(latLen)", durationS: durS, dpMedianMs: median(dps), teMedianMs: median(tes), condMedianMs: 0, veMedianMs: median(ves), voMedianMs: median(vos), totalMedianMs: med, totalP95Ms: p95(tots), rtfx: durS / max(med / 1000.0, 1e-6))
}

@available(macOS 15.0, *)
func runPathB(mode: String, root: String, bucket: String, warmup: Int, iters: Int, vocoderModel: String) throws -> BenchResult {
    let pb = "\(root)/path_b"
    let (tb, lb): (Int, Int) = bucket == "t64_l64" ? (64, 64) : (128, 128)
    let veName = mode == "path_b_unroll8_w8" ? "ve_unroll8_w8" : "ve_unroll8_fp16"

    let dp = try loadModel("\(pb)/DurationPredictor_v2.mlmodelc", functionName: "t\(tb)")
    let te = try loadModel("\(pb)/TextEncoder_v2.mlmodelc", functionName: "t\(tb)")
    let cond = try loadModel("\(pb)/CondPrecompute_v2.mlmodelc", functionName: "t\(tb)")
    let ve = try loadModel("\(pb)/\(veName).mlmodelc", functionName: bucket)
    let vo = try loadModel("\(pb)/\(vocoderModel).mlmodelc", functionName: "l\(lb)")

    // Inputs & zero-copy pre-allocated outputBackings
    let dpChar = try makeArray([1, 64, 1, tb], .float16)
    let sdp = try makeArray([1, 128, 1, 1], .float16)
    let tmask = try makeArray([1, 1, 1, tb], .float16)
    let dpBias = try makeArray([1, 1, tb + 1, tb + 1], .float16)
    let teChar = try makeArray([1, 256, 1, tb], .float16)
    let sttl = try makeArray([1, 256, 1, 50], .float16)
    let teBias = try makeArray([1, 1, tb, tb], .float16)
    let cosK = try makeArray([1, 1, tb, 32], .float16)
    let sinK = try makeArray([1, 1, tb, 32], .float16)
    let cosQ = try makeArray([1, 1, lb, 32], .float16)
    let sinQ = try makeArray([1, 1, lb, 32], .float16)
    let z0 = try makeArray([1, 144, 1, lb], .float16)
    let lmask = try makeArray([1, 1, 1, lb], .float16)
    let kBias = try makeArray([1, 1, 1, tb], .float16)

    let durOut = try makeArray([1], .float16)
    let teOut = try makeArray([1, 256, 1, tb], .float16)
    let tkOut = try makeArray([4, 8, 64, tb], .float16)
    let tvOut = try makeArray([4, 8, tb, 64], .float16)
    let skOut = try makeArray([4, 2, 128, 50], .float16)
    let svOut = try makeArray([4, 2, 50, 128], .float16)
    let xtOut = try makeArray([1, 144, 1, lb], .float16)
    let wavOut = try makeArray([1, lb * 3072], .float16)

    let dpIn = try MLDictionaryFeatureProvider(dictionary: ["char_embeds": dpChar, "style_dp_flat": sdp, "text_mask": tmask, "attn_bias": dpBias])
    let teIn = try MLDictionaryFeatureProvider(dictionary: ["char_embeds": teChar, "style_ttl": sttl, "text_mask": tmask, "attn_bias": teBias])
    let condIn = try MLDictionaryFeatureProvider(dictionary: ["text_emb": teOut, "style_ttl": sttl, "cos_k": cosK, "sin_k": sinK])
    let veIn = try MLDictionaryFeatureProvider(dictionary: [
        "noisy_latent": z0, "text_k_all": tkOut, "text_v_all": tvOut,
        "style_k_all": skOut, "style_v_all": svOut,
        "latent_mask": lmask, "k_bias": kBias,
        "cos_q": cosQ, "sin_q": sinQ, "cos_k": cosK, "sin_k": sinK,
    ])
    let voIn = try MLDictionaryFeatureProvider(dictionary: ["latent": xtOut])

    let dpOpts = MLPredictionOptions(); dpOpts.outputBackings = ["duration": durOut]
    let teOpts = MLPredictionOptions(); teOpts.outputBackings = ["text_emb": teOut]
    let condOpts = MLPredictionOptions(); condOpts.outputBackings = ["text_k_all": tkOut, "text_v_all": tvOut, "style_k_all": skOut, "style_v_all": svOut]
    let veOpts = MLPredictionOptions(); veOpts.outputBackings = ["denoised_latent": xtOut]
    let voOpts = MLPredictionOptions(); voOpts.outputBackings = ["wav": wavOut]

    var dps = [Double](), tes = [Double](), conds = [Double](), ves = [Double](), vos = [Double](), tots = [Double]()
    for i in 0..<(warmup + iters) {
        let t0 = nowMs()
        _ = try dp.prediction(from: dpIn, options: dpOpts)
        let t1 = nowMs()
        _ = try te.prediction(from: teIn, options: teOpts)
        let t2 = nowMs()
        _ = try cond.prediction(from: condIn, options: condOpts)
        let t3 = nowMs()
        _ = try ve.prediction(from: veIn, options: veOpts)
        let t4 = nowMs()
        _ = try vo.prediction(from: voIn, options: voOpts)
        let t5 = nowMs()
        if i >= warmup {
            dps.append(t1 - t0); tes.append(t2 - t1); conds.append(t3 - t2); ves.append(t4 - t3); vos.append(t5 - t4); tots.append(t5 - t0)
        }
    }
    let durS = Double(lb * 3072) / 44100.0
    let med = median(tots)
    return BenchResult(mode: mode, bucket: bucket, durationS: durS, dpMedianMs: median(dps), teMedianMs: median(tes), condMedianMs: median(conds), veMedianMs: median(ves), voMedianMs: median(vos), totalMedianMs: med, totalP95Ms: p95(tots), rtfx: durS / max(med / 1000.0, 1e-6))
}

let args = Array(CommandLine.arguments.dropFirst())
var mode = "path_b_unroll8"
var root = "experiments/models/supertonic3-bench"
var bucket = "t128_l128"
var warmup = 3
var iters = 10
var vocoderModel = "Vocoder_v2"
var i = 0
while i < args.count {
    switch args[i] {
    case "--mode": mode = args[i + 1]; i += 2
    case "--bench-root": root = args[i + 1]; i += 2
    case "--bucket": bucket = args[i + 1]; i += 2
    case "--warmup": warmup = Int(args[i + 1]) ?? 3; i += 2
    case "--iters": iters = Int(args[i + 1]) ?? 10; i += 2
    case "--vocoder": vocoderModel = args[i + 1]; i += 2
    default: i += 1
    }
}

guard #available(macOS 15.0, *) else {
    fputs("Requires macOS 15.0+\n", stderr)
    exit(1)
}
let res: BenchResult
do {
    if mode == "path_a" {
        let ll = bucket == "t64_l64" ? 34 : 106
        res = try runPathA(root: root, warmup: warmup, iters: iters, latLen: ll)
    } else {
        res = try runPathB(mode: mode, root: root, bucket: bucket, warmup: warmup, iters: iters, vocoderModel: vocoderModel)
    }
    let enc = JSONEncoder()
    enc.outputFormatting = [.prettyPrinted, .sortedKeys]
    print(String(data: try enc.encode(res), encoding: .utf8)!)
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(1)
}
