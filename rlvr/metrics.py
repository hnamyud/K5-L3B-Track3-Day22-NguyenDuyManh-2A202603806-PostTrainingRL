"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, and k must be ints")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, and families must be non-empty dicts with identical keys")

    by_family: dict[str, list[float]] = {}
    all_deltas: list[float] = []
    for task_id in sorted(a.keys()):
        if not _is_nonempty_str(task_id):
            raise ValueError("All IDs must be non-empty strings")
        va = a[task_id]
        vb = b[task_id]
        fam = families[task_id]
        if not _is_finite_number(va) or not _is_finite_number(vb):
            raise ValueError("All values in a and b must be finite numbers")
        if not _is_nonempty_str(fam):
            raise ValueError("All family names must be non-empty strings")
        delta = float(va) - float(vb)
        by_family.setdefault(fam, []).append(delta)
        all_deltas.append(delta)

    total_n = len(all_deltas)
    point = sum(all_deltas) / total_n
    family_groups = [by_family[fam] for fam in sorted(by_family)]

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in family_groups:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _aggregate_group(group_rows: list[dict], k_values: list[int]) -> dict:
    by_id: dict[str, list[dict]] = {}
    for row in group_rows:
        by_id.setdefault(row["id"], []).append(row)

    result: dict[str, float] = {}
    for k in k_values:
        per_id_pass = []
        for id_rows in by_id.values():
            sampled = [r for r in id_rows if not r["greedy"]]
            n = len(sampled)
            c = sum(r["correct"] for r in sampled)
            per_id_pass.append(pass_at_k(n, c, k))
        result[f"pass_at_{k}"] = float(sum(per_id_pass) / len(per_id_pass))

    greedy_rows = [r for r in group_rows if r["greedy"]]
    result["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
    result["format_rate"] = float(sum(1 for r in group_rows if r["formatted"]) / len(group_rows))
    result["truncation_rate"] = float(sum(1 for r in group_rows if r["truncated"]) / len(group_rows))
    result["mean_length"] = float(sum(r["length"] for r in group_rows) / len(group_rows))
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if isinstance(k_list, (str, bytes)) or not hasattr(k_list, "__iter__"):
        raise ValueError("k_list must be a sequence of unique positive ints")
    k_values = list(k_list)
    if not k_values or any(not _is_int(k) or k < 1 for k in k_values) or len(set(k_values)) != len(k_values):
        raise ValueError("k_list must contain unique positive ints")

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_family: dict[tuple[str, str], str] = {}
    pair_indices: dict[tuple[str, str], set[int]] = {}
    pair_greedy: dict[tuple[str, str], int] = {}
    pair_sampled: dict[tuple[str, str], int] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        pair = (ckpt, task_id)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError(f"Conflicting family for {pair}")
        pair_family[pair] = fam

        seen_idx = pair_indices.setdefault(pair, set())
        if sample_idx in seen_idx:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair}")
        seen_idx.add(sample_idx)

        if greedy:
            pair_greedy[pair] = pair_greedy.get(pair, 0) + 1
        else:
            pair_sampled[pair] = pair_sampled.get(pair, 0) + 1

        by_ckpt.setdefault(ckpt, []).append(row)

    max_k = max(k_values)
    for pair in pair_family:
        if pair_greedy.get(pair, 0) != 1:
            raise ValueError(f"Pair {pair} must have exactly one greedy row")
        n_sampled = pair_sampled.get(pair, 0)
        if n_sampled < 1 or max_k > n_sampled:
            raise ValueError(f"Pair {pair} has {n_sampled} sampled rows, need at least {max_k}")

    summary: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_summary = _aggregate_group(ckpt_rows, k_values)
        by_fam_rows: dict[str, list[dict]] = {}
        for r in ckpt_rows:
            by_fam_rows.setdefault(r["family"], []).append(r)
        ckpt_summary["by_family"] = {
            fam: _aggregate_group(by_fam_rows[fam], k_values)
            for fam in sorted(by_fam_rows)
        }
        summary[ckpt] = ckpt_summary
    return summary
