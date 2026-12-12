import csv
import os
import re
import subprocess
import time

TRTEXEC = "/usr/src/tensorrt/bin/trtexec"
MANIFEST_PATH = "manifest.csv"
ONNX_DIR = "onnx_models"
OUTPUT_CSV = "lut_jetson_nano.csv"
LOG_DIR = "trt_logs"
PRECISIONS = ["FP32", "FP16"]

os.makedirs(LOG_DIR, exist_ok=True)


def parse_trt_log(log_text):
    metrics = {
        "mean_ms": "",
        "median_ms": "",
        "p99_ms": "",
        "device_mem_mb": "",
        "weights_mem_mb": "",
        "activation_mem_mb": "",
        "status": "OK",
    }

    if "&&&& FAILED" in log_text or "Segmentation fault" in log_text:
        metrics["status"] = "FAILED"
        return metrics

    # Parse GPU Compute Time (TensorRT 8.x trên JetPack 4.6)
    m_mean = re.search(r"GPU Compute Time:.*?mean\s*=\s*([0-9.]+)\s*ms", log_text)
    if not m_mean:
        m_mean = re.search(r"mean\s*[:=]\s*([0-9.]+)\s*ms", log_text)
    if m_mean:
        metrics["mean_ms"] = round(float(m_mean.group(1)), 4)

    m_med = re.search(r"GPU Compute Time:.*?median\s*=\s*([0-9.]+)\s*ms", log_text)
    if m_med:
        metrics["median_ms"] = round(float(m_med.group(1)), 4)

    m_p99 = re.search(r"GPU Compute Time:.*?percentile\(99%\)\s*=\s*([0-9.]+)\s*ms", log_text)
    if m_p99:
        metrics["p99_ms"] = round(float(m_p99.group(1)), 4)

    # Parse Memory (MiB / MB / bytes)
    m_dev = re.search(r"Total Device Allocation Memory:\s*([0-9.]+)", log_text)
    if m_dev:
        val = float(m_dev.group(1))
        metrics["device_mem_mb"] = round(val / (1024 * 1024) if val > 10000 else val, 3)

    m_w = re.search(r"(?:Total Weights Memory|Loaded engine size):\s*([0-9.]+)", log_text)
    if m_w:
        val = float(m_w.group(1))
        metrics["weights_mem_mb"] = round(val / (1024 * 1024) if val > 10000 else val, 3)

    m_act = re.search(r"(?:Total Activation Memory|activation device memory of size)\s*[:=]?\s*([0-9.]+)", log_text)
    if m_act:
        val = float(m_act.group(1))
        metrics["activation_mem_mb"] = round(val / (1024 * 1024) if val > 10000 else val, 3)

    if metrics["mean_ms"] == "":
        metrics["status"] = "PARSE_ERR"
    return metrics


def main():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    done_keys = set()
    if os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("status") == "OK":
                    done_keys.add((r["filename"], r["precision"]))

    fieldnames = list(rows[0].keys()) + [
        "precision", "mean_ms", "median_ms", "p99_ms",
        "device_mem_mb", "weights_mem_mb", "activation_mem_mb", "status"
    ]

    write_header = not os.path.exists(OUTPUT_CSV)
    out_f = open(OUTPUT_CSV, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()

    total_tasks = len(rows) * len(PRECISIONS)
    idx = 0

    for row in rows:
        fname = row["filename"]
        onnx_path = os.path.join(ONNX_DIR, fname)

        for prec in PRECISIONS:
            idx += 1
            if (fname, prec) in done_keys:
                print("[{}/{}] SKIP (đã đo): {} [{}]".format(idx, total_tasks, fname, prec))
                continue

            cmd = [
                TRTEXEC,
                "--onnx=" + onnx_path,
                "--workspace=512",
                "--warmUp=500",
                "--iterations=100",
                "--avgRuns=50",
            ]
            if prec == "FP16":
                cmd.append("--fp16")

            print("[{}/{}] Đang đo: {} [{}] ...".format(idx, total_tasks, fname, prec), flush=True)
            t0 = time.time()
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
            )
            elapsed = round(time.time() - t0, 1)

            log_file = os.path.join(LOG_DIR, "{}_{}.log".format(fname, prec))
            with open(log_file, "w", encoding="utf-8") as lf:
                lf.write(proc.stdout)

            metrics = parse_trt_log(proc.stdout)
            out_row = dict(row)
            out_row["precision"] = prec
            out_row.update(metrics)
            writer.writerow(out_row)
            out_f.flush()

            print(
                "    -> {} | mean={} ms | dev_mem={} MB ({}s)".format(
                    metrics["status"], metrics["mean_ms"], metrics["device_mem_mb"], elapsed
                )
            )

    out_f.close()
    print("\nHOÀN TẤT! Kết quả đã lưu tại: {}".format(OUTPUT_CSV))


if __name__ == "__main__":
    main()
