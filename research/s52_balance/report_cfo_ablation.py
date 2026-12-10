"""Independently audit sealed no-CFO predictions and export the supplemental report.

Reads sealed CSV/JSON artifacts only; never opens target IQ or performs inference.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUB = HERE / "results"
EXEC = Path("D:/crossatten/.execution-s66-osu-cfo")
PARENT = Path("D:/crossatten/.execution-s51/final")
S51 = ROOT / "research/s51_physics/results/final"
REG = PUB / "OSU_CFO_ABLATION_REGISTRATION.json"
FIT = PUB / "OSU_CFO_ABLATION_FITS_SEAL.json"
EVAL = PUB / "OSU_CFO_ABLATION_EVALUATION_SEAL.json"
ARMS = ("HStem-MHA", "CM-LP-FR-MHA")
SEEDS = (5101, 5102, 5103)
SITES = ("location1", "location2", "location3")
LABELS = {"HStem-MHA": "HStem", "CM-LP-FR-MHA": "FR"}
LOCATIONS = {"location1": "室内", "location2": "室外", "location3": "办公室"}
FROZEN_MAIN = {
    "research/s65_external_audit/results/FINAL_EIGHT_TASK_SUMMARY.csv":
        "311f3e2c43ffa20a0bf09bd8ec0b59679ac7fd47a6c009a933589e964dbaa2f6",
    "research/s61_convergence/evidence/FINAL_MODEL_CONFIG.json":
        "67fb587a5eae2a9dfc7d6f1b7656db69f414fbdbc2b2a0b1f336c8752f361277",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\n")


def write_csv(path, data):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def close(a, b):
    assert math.isfinite(float(a)) and abs(float(a) - float(b)) < 0.0001, (a, b)


def scores(cell):
    matrix = [[0] * 10 for _ in range(10)]
    for r in cell:
        truth, guess = int(r["tx"]) - 1, int(r["pred_tx"]) - 1
        assert 0 <= truth < 10 and 0 <= guess < 10
        matrix[truth][guess] += 1
        assert int(r["correct"]) == int(truth == guess)
    counts = [sum(row) for row in matrix]
    assert counts == [40] * 10, counts
    accuracy = 100 * sum(matrix[i][i] for i in range(10)) / 400
    macro_f1 = 10 * sum(2 * matrix[i][i] / (counts[i] + sum(row[i] for row in matrix))
                        for i in range(10))
    recalls = {i + 1: 100 * matrix[i][i] / counts[i] for i in range(10)}
    return accuracy, macro_f1, recalls


def main():
    reg, fit, evaluation = read(REG), read(FIT), read(EVAL)
    assert len(reg["jobs"]) == fit["fit_count"] == evaluation["fit_count"] == 6
    assert fit["status"] == "ALL_SIX_SOURCE_FITS_SEALED" and evaluation["status"] == "PASS"
    assert fit["registration_sha256"] == evaluation["registration_sha256"] == sha(REG)
    assert evaluation["fit_seal_sha256"] == sha(FIT)
    assert fit["total_updates"] == 75600 and fit["target_data_accessed"] is False
    assert evaluation["main_table_modified"] is False
    assert evaluation["target_selection_or_tuning"] is False
    assert sha(HERE / "osu_cfo_ablation.py") == reg["code_sha256"]["runner"]
    for name, digest in evaluation["files_sha256"].items():
        assert sha(PUB / name) == digest, name
    for name, digest in FROZEN_MAIN.items():
        assert sha(ROOT / name) == digest, "Frozen main artifact changed: " + name

    parent_seal = read(PARENT / "S51_C_CHECKPOINT_SEAL.json")
    assert sha(PARENT / "S51_C_CHECKPOINT_SEAL.json") == reg["code_sha256"]["s51_c_fit_seal"]
    parents = {(r["job"]["arm"], r["job"]["seed_label"]): r for r in parent_seal["fits"]}
    training = []
    for job, sealed in zip(reg["jobs"], fit["fits"], strict=True):
        directory = EXEC / "runs" / job["id"]
        result = read(directory / "result.json")
        assert result == sealed and result["job"] == job
        assert result["provenance"] == fit["provenance"]
        assert result["provenance"]["source_only"] is True
        assert result["provenance"]["target_accessed"] is False
        assert result["epochs_completed"] == 200 and result["updates"] == 12600
        assert result["training_views"] == 1600000
        for name, digest in result["sealed_sha256"].items():
            assert sha(directory / name) == digest, (job["id"], name)
        history = rows(directory / "history.csv")
        assert [int(r["epoch"]) for r in history] == list(range(1, 201))
        assert all(math.isfinite(float(r[k])) for r in history
                   for k in ("training_loss", "source_validation_ce", "source_validation_accuracy", "learning_rate"))
        chosen = min(history, key=lambda r: float(r["source_validation_ce"]))
        assert int(chosen["epoch"]) == result["selected_epoch"]
        close(chosen["source_validation_ce"], result["validation_ce"])
        parent = parents[(job["arm"], job["seed_label"])]
        for name, digest in parent["sealed_sha256"].items():
            assert sha(PARENT / parent["job"]["id"] / name) == digest
        assert job["seed"] == parent["job"]["seed"]
        assert job["shared_initial_sha256"] == parent["job"]["shared_initial_sha256"]
        training.append(dict(arm=job["arm"], seed=job["seed_label"], epochs=200, updates=12600,
                             selected_epoch=result["selected_epoch"], source_validation_ce=result["validation_ce"],
                             checkpoint_sha256=result["sealed_sha256"]["model.pt"]))
        exported = PUB / "cfo_fits" / job["id"]
        exported.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "history.csv", "result.json"):
            (exported / name).write_bytes((directory / name).read_bytes())

    predicted = rows(PUB / "OSU_CFO_ABLATION_PREDICTIONS.csv")
    assert len(predicted) == evaluation["prediction_rows"] == 7200
    base = [r for r in rows(S51 / "S51_C_PREDICTIONS.csv") if r["model"] in ARMS]
    assert len(base) == 7200
    keys = lambda r, arm_field: (r[arm_field], int(r["seed"]), r["location"], int(r["packet_index"]))
    original = {keys(r, "model"): r for r in base}
    new = {keys(r, "arm"): r for r in predicted}
    assert len(new) == len(predicted) and new.keys() == original.keys()
    cells, base_cells = defaultdict(list), defaultdict(list)
    for key, r in new.items():
        reference = original[key]
        assert (r["iq_sha256"], r["tx"]) == (reference["iq_sha256"], reference["tx"])
        assert len(r["iq_sha256"]) == 64
        cells[key[:3]].append(r)
        base_cells[key[:3]].append(reference)
    assert len(cells) == 18
    per_seed = {
        (r["arm"], int(r["seed"]), r["location"]): r
        for r in rows(PUB / "OSU_CFO_ABLATION_PER_SEED_SITE.csv")}
    per_tx = {(r["arm"], int(r["seed"]), r["location"], int(r["tx"])): r
              for r in rows(PUB / "OSU_CFO_ABLATION_PER_TX.csv")}
    assert len(per_seed) == 18 and len(per_tx) == 180
    measured, reference_scores = {}, {}
    for key in cells:
        measured[key], reference_scores[key] = scores(cells[key]), scores(base_cells[key])
        acc, f1, recalls = measured[key]
        base_acc, base_f1, _ = reference_scores[key]
        r = per_seed[key]
        for value, expected in ((r["accuracy_pct"], acc), (r["macro_f1_pct"], f1),
                                (r["paired_A2_accuracy_pct"], base_acc),
                                (r["paired_A2_macro_f1_pct"], base_f1),
                                (r["paired_accuracy_delta_pp"], acc - base_acc),
                                (r["paired_macro_f1_delta_pp"], f1 - base_f1)):
            close(value, expected)
        for tx, value in recalls.items():
            close(per_tx[(*key, tx)]["recall_pct"], value)

    overall = {r["arm"]: r for r in rows(PUB / "OSU_CFO_ABLATION_SUMMARY.csv")}
    site_summary = {(r["arm"], r["location"]): r
                    for r in rows(PUB / "OSU_CFO_ABLATION_SITE_SUMMARY.csv")}
    for arm in ARMS:
        for metric, index in (("accuracy", 0), ("macro_f1", 1)):
            seed_means = [stats.mean(measured[(arm, seed, site)][index] for site in SITES) for seed in SEEDS]
            baseline_means = [stats.mean(reference_scores[(arm, seed, site)][index] for site in SITES)
                              for seed in SEEDS]
            close(overall[arm][metric + "_mean_pct"], stats.mean(seed_means))
            close(overall[arm][metric + "_seed_sd_pp"], stats.stdev(seed_means))
            close(overall[arm]["paired_A2_" + metric + "_mean_pct"], stats.mean(baseline_means))
            close(overall[arm]["paired_" + metric + "_delta_mean_pp"],
                  stats.mean(a - b for a, b in zip(seed_means, baseline_means)))
            for site in SITES:
                values = [measured[(arm, seed, site)][index] for seed in SEEDS]
                close(site_summary[(arm, site)][metric + "_mean_pct"], stats.mean(values))
                close(site_summary[(arm, site)][metric + "_seed_sd_pp"], stats.stdev(values))

    device_summary = []
    for arm in ARMS:
        for tx in (1, 7):
            values = [measured[(arm, seed, "location3")][2][tx] for seed in SEEDS]
            refs = [reference_scores[(arm, seed, "location3")][2][tx] for seed in SEEDS]
            device_summary.append(dict(arm=arm, location="location3", tx=tx,
                A2_recall_mean_pct=stats.mean(refs), no_CFO_recall_mean_pct=stats.mean(values),
                no_CFO_recall_seed_sd_pp=stats.stdev(values), paired_recall_delta_pp=stats.mean(values) - stats.mean(refs)))
    write_csv(PUB / "OSU_CFO_ABLATION_OFFICE_TX1_TX7.csv", device_summary)
    write_csv(PUB / "OSU_CFO_ABLATION_TRAINING_SUMMARY.csv", training)

    recovery = read(EXEC / "RECOVERY_STATUS.json") if (EXEC / "RECOVERY_STATUS.json").exists() else {}
    recovery_events = read(EXEC / "RECOVERY_EVENTS.json")["events"]
    evidence = dict(status="PASS", audited_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        registration_sha256=sha(REG), fit_seal_sha256=sha(FIT), evaluation_seal_sha256=sha(EVAL),
        complete_fits=6, epochs=1200, optimizer_updates=75600, training_views=9600000,
        prediction_rows=7200, independently_recomputed_site_seed_cells=18, device_recalls=180,
        paired_packet_hashes_and_labels_verified=7200, source_checkpoint_selection_verified=True,
        frozen_main_artifacts_sha256=FROZEN_MAIN, target_arrays_opened_by_audit=False,
        main_table_modified=False, development_stage_mechanism_experiment=True,
        recovery=dict(resumed_arm="CM-LP-FR-MHA", resumed_seed=5102, resume_events=recovery_events,
                      completed_fits_reused=4, config_or_scientific_code_changed=False,
                      recovery_status=recovery.get("status", "UNAVAILABLE")))
    write_json(PUB / "OSU_CFO_ABLATION_VERIFICATION.json", evidence)
    write_json(PUB / "OSU_CFO_ABLATION_EXECUTION_STATUS.json", dict(
        status="TRAINING_EVALUATION_AND_INDEPENDENT_AUDIT_COMPLETE", checked_at=evidence["audited_at"],
        completed_fits=6, expected_fits=6, target_evaluation_performed=True,
        independent_verification="PASS", main_table_modified=False, recovery=evidence["recovery"]))

    text = ["# OSU A2 去除 CFO 补充机制实验", "",
        "六次预注册训练全部完成：HStem、CM-LP-FR 各三个固定种子 5101/5102/5103，"
        "每次 200 轮、12,600 次更新，总计 75,600 次更新。仅将 A2 的额外随机 CFO 从 ±150 Hz 设为 0；"
        "随机相位、原 Ma 信道分支及其噪声、AWGN、双视图、优化器和源验证选模规则均沿用 S51-C。", "",
        "这是已观察 OSU 目标结果后的开发阶段补充机制实验。以下结果不参与重新选种子、超参数或统一主模型；"
        "冻结的八项任务主表与最终配置 SHA-256 均保持一致。", "",
        "## 三位置等权总体结果", "",
        "总体指标先在每种子内等权平均三个位置，再对三个种子取平均；± 为种子样本标准差（百分点）。"
        "Macro-F1 也按位置等权平均，未将三个位置的混淆矩阵直接池化。", "",
        "| 结构 | A2 Acc | no-CFO Acc ± SD | ΔAcc (pp) | A2 Macro-F1 | no-CFO Macro-F1 ± SD | ΔF1 (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        r = overall[arm]
        text.append(f"| {LABELS[arm]} | {float(r['paired_A2_accuracy_mean_pct']):.3f} | "
                    f"{float(r['accuracy_mean_pct']):.3f} ± {float(r['accuracy_seed_sd_pp']):.3f} | "
                    f"{float(r['paired_accuracy_delta_mean_pp']):+.3f} | {float(r['paired_A2_macro_f1_mean_pct']):.3f} | "
                    f"{float(r['macro_f1_mean_pct']):.3f} ± {float(r['macro_f1_seed_sd_pp']):.3f} | "
                    f"{float(r['paired_macro_f1_delta_mean_pp']):+.3f} |")
    text += ["", "## 逐位置结果", "", "| 结构 | 位置 | A2 Acc | no-CFO Acc ± SD | ΔAcc (pp) | no-CFO Macro-F1 | ΔF1 (pp) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        for site in SITES:
            r = site_summary[(arm, site)]
            base_acc = stats.mean(reference_scores[(arm, seed, site)][0] for seed in SEEDS)
            text.append(f"| {LABELS[arm]} | {LOCATIONS[site]} | {base_acc:.3f} | "
                f"{float(r['accuracy_mean_pct']):.3f} ± {float(r['accuracy_seed_sd_pp']):.3f} | "
                f"{float(r['paired_accuracy_delta_mean_pp']):+.3f} | {float(r['macro_f1_mean_pct']):.3f} | "
                f"{float(r['paired_macro_f1_delta_mean_pp']):+.3f} |")
    text += ["", "## 办公室 TX1 / TX7", "", "| 结构 | 设备 | A2 Recall | no-CFO Recall ± SD | 配对差 (pp) |",
             "|---|---|---:|---:|---:|"]
    for r in device_summary:
        text.append(f"| {LABELS[r['arm']]} | TX{r['tx']} | {r['A2_recall_mean_pct']:.3f} | "
                    f"{r['no_CFO_recall_mean_pct']:.3f} ± {r['no_CFO_recall_seed_sd_pp']:.3f} | "
                    f"{r['paired_recall_delta_pp']:+.3f} |")
    text += ["", "## 训练与独立核验", "", "| 结构 | 种子 | 完成轮数 | 源验证选中轮次 | 最低源验证 CE |",
             "|---|---:|---:|---:|---:|"]
    for r in training:
        text.append(f"| {LABELS[r['arm']]} | {r['seed']} | 200 | {r['selected_epoch']} | {r['source_validation_ce']:.6f} |")
    text += ["", "训练曾两次中断，FR 5102 分别从第 11 轮和第 137 轮检查点恢复；"
        "2026-12-10 核查时机器已于当日 21:31 重启，旧训练和收尾进程均已退出。"
        "本次复用四次已封存结果，继续 FR 5102，并完成 FR 5103。恢复时核对配置、源数据、父权重与科学代码哈希；"
        "未修改注册或训练实现。全部六次封存后才打开目标 IQ 进行统一评价。", "",
        "独立核验从 7,200 条逐包预测重算 18 个位置/种子单元的 Accuracy、Macro-F1、"
        "180 个设备召回率及总体均值/样本标准差；与原 A2 逐包匹配哈希和标签，"
        "并核对每次训练 200 轮、有限损失和最早最低源验证 CE 选模。该核验没有再次读取目标 IQ 或重复推理。", "",
        "## 解释边界", "",
        "去除 CFO 后的办公室收益与室外变化需要一起解读。六次训练只能检验当前固定数据、配方和三个种子下的 CFO 干预效果；"
        "不能由平均指标单独推出 CFO 是所有退化的唯一原因，也不能将本次最高分替换为独立泛化主成绩。", "",
        "原 A2 权重来自 S51-C，环境和历史实现已保留溯源。no-CFO 使用相同种子和初始化，"
        "且仍消耗 CFO 抽样位以维持后续增强随机流；恢复使用保存的模型、优化器和 RNG 状态。", "",
        "## 复现与文件", "", "```powershell", "python research/s52_balance/osu_cfo_ablation.py",
        "python research/s52_balance/report_cfo_ablation.py", "```", "",
        "训练入口按注册依赖本机 S50/S51 冻结 IQ 路径与父权重。"
        "已有评价封存时入口只校验产物，不再次读取目标 IQ。", "",
        "- `OSU_CFO_ABLATION_REGISTRATION.json`：训练前注册与依赖哈希。",
        "- `OSU_CFO_ABLATION_FITS_SEAL.json`：六次完整训练封存。",
        "- `OSU_CFO_ABLATION_EVALUATION_SEAL.json`：一次目标评价的文件封存。",
        "- `OSU_CFO_ABLATION_PREDICTIONS.csv`：全部 7,200 条逐包预测。",
        "- `OSU_CFO_ABLATION_{PER_SEED_SITE,PER_TX,SITE_SUMMARY,SUMMARY}.csv`：完整指标。",
        "- `OSU_CFO_ABLATION_OFFICE_TX1_TX7.csv`：重点设备召回率。",
        "- `OSU_CFO_ABLATION_TRAINING_SUMMARY.csv`：逐 fit 预算、选中轮次和权重摘要。",
        "- `OSU_CFO_ABLATION_VERIFICATION.json`：独立重算与冻结主表校验。", ""]
    (PUB / "OSU_CFO_ABLATION_REPORT.zh-CN.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
