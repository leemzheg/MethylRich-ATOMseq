# -*- coding: UTF-8 -*-
"""HISAT-3N alignment and XM/XR/XG methylation tags."""
import os
import subprocess

from .. import config as cfgmod
from ..log import get_logger
from ..shell import is_done, mark_done, run_command, which_or_die

_OP = {0: "M", 1: "I", 2: "D", 4: "S"}


def create_xm_tag(reference_seq, query_seq, ref_base, alt_base, cpg_base):
    """按参考/观测碱基生成 XM 字符串（Z/z=CpG 甲基化/未甲基化，X/x=CHG，H/h=CHH，U/u=CHN/CN）。"""
    tag = []
    n = len(reference_seq)
    for i in range(n - 2):
        next_one, next_two = i + 1, i + 2
        if reference_seq[i] != ref_base:
            tag.append(".")
        elif reference_seq[i] == "I":
            tag.append(".")
        elif next_one == n - 3:  # second-to-last base
            if reference_seq[next_one] == cpg_base:
                tag.append(_call(query_seq[i], ref_base, alt_base, "Z", "z"))
            elif query_seq[next_two] == "S":
                tag.append(_call(query_seq[i], ref_base, alt_base, "U", "u"))
            else:
                tag.append(
                    _context_call(reference_seq, query_seq, i, next_one, next_two,
                                  ref_base, alt_base, cpg_base, tail=False)
                )
        elif i == n - 3:  # last base
            if query_seq[next_one] == "S":
                tag.append(_call(query_seq[i], ref_base, alt_base, "U", "u"))
            elif reference_seq[next_one] == cpg_base:
                tag.append(_call(query_seq[i], ref_base, alt_base, "Z", "z"))
            else:
                tag.append(
                    _context_call(reference_seq, query_seq, i, next_one, next_two,
                                  ref_base, alt_base, cpg_base, tail=True)
                )
        else:
            tag.append(
                _context_call(reference_seq, query_seq, i, next_one, next_two,
                              ref_base, alt_base, cpg_base, tail=False, with_indel=True)
            )
    return "".join(tag)


def _call(observed, ref_base, alt_base, upper, lower):
    if observed == ref_base:
        return upper
    if observed == alt_base:
        return lower
    return "."


def _context_call(ref, query, i, next_one, next_two, ref_base, alt_base, cpg_base,
                  tail, with_indel=False):
    """非 CpG 直接相邻位的上下文判定（CHG/CHH/CHN/CN/CI）。"""
    nxt1, nxt2 = ref[next_one], ref[next_two]
    at = ("A", "T", ref_base)
    if nxt1 == cpg_base:  # CpG
        return _call(query[i], ref_base, alt_base, "Z", "z")
    if nxt1 in at and nxt2 == cpg_base:  # CHG
        return _call(query[i], ref_base, alt_base, "X", "x")
    if nxt1 in at and nxt2 in at:  # CHH
        return _call(query[i], ref_base, alt_base, "H", "h")
    if nxt1 in at and nxt2 == "N":  # CHN
        return _call(query[i], ref_base, alt_base, "U", "u")
    if nxt1 == "N":  # CN
        # keep lowercase u for CN at the last base
        return "u" if tail else _call(query[i], ref_base, alt_base, "U", "u")
    if with_indel and nxt1 == "I":  # CI
        return _call(query[i], ref_base, alt_base, "U", "u")
    if with_indel and nxt1 in at and nxt2 == "I":  # CHI
        return _call(query[i], ref_base, alt_base, "U", "u")
    return "."


def alignment_align(reference_seq, query_seq, cigartuples, strand=None):
    """把参考/read 按 CIGAR 拉平，生成整条 read 的 XM。"""
    extend = reference_seq[-2:]
    reference_seq = reference_seq[:-2]
    head_tag = tail_tag = ""
    ref_pos = query_pos = insert_pos = 0
    final_ref, final_query = [], []
    for index, tup in enumerate(cigartuples):
        op = _OP.get(tup[0])
        if op is None:
            raise ValueError("CIGAR 里出现未支持的操作：%s" % (tup,))
        length = tup[1]
        if op == "S" and index == 0:
            query_seq = query_seq[length:]
            head_tag = "." * length
        elif op == "M":
            final_ref.append(reference_seq[ref_pos:ref_pos + length])
            final_query.append(query_seq[query_pos:query_pos + length])
            ref_pos += length
            query_pos += length
            insert_pos += length
        elif op == "I":
            final_ref.append("I" * length)
            final_query.append(query_seq[query_pos:query_pos + length])
            query_pos += length
        elif op == "D":
            ref_pos += length
        elif op == "S":  # soft clip
            final_query.append("S" * length)
            query_seq = query_seq[:-length]
            tail_tag = "." * length
    final_ref = "".join(final_ref) + extend
    final_query = "".join(final_query) + "**"
    if strand == "CT":
        body = create_xm_tag(final_ref, final_query, "C", "T", "G")
    else:
        body = create_xm_tag(final_ref, final_query, "G", "A", "C")[::-1]
    return head_tag + body + tail_tag


class XmAnnotator:
    """给一条 read 打 XR/XG/XM 标签；参考序列按染色体缓存，避免每条 read 都 open fasta。"""

    def __init__(self, index_prefix):
        import pysam  # lazy import
        self.fasta = pysam.FastaFile(index_prefix + ".fa")

    def annotate(self, read):
        try:
            yz = read.get_tag("YZ")
        except KeyError:
            return read  # leave reads without YZ unchanged
        if yz == "+":
            read.set_tag("XR", "CT" if read.is_forward else "GA")
            ref = self.fasta.fetch(read.reference_name, read.reference_start,
                                   read.reference_end + 2).upper()
            xm = alignment_align(ref, read.seq, read.cigartuples, strand="CT")
        else:
            read.set_tag("XR", "GA" if read.is_forward else "CT")
            if read.reference_start > 1:
                ref = self.fasta.fetch(read.reference_name, read.reference_start - 2,
                                       read.reference_end).upper()[::-1]
            else:
                ref = self.fasta.fetch(read.reference_name, read.reference_start,
                                       read.reference_end).upper()[::-1] + "NN"
            xm = alignment_align(ref, read.seq[::-1], read.cigartuples[::-1], strand="GA")
        read.set_tag("XG", "CT" if yz == "+" else "GA")
        read.set_tag("XM", xm)
        return read

    def close(self):
        self.fasta.close()


def run(cfg, pool, sample, umi_fq, outdir, log_dir):
    """hisat-3n 比对并写带 XM 的 bam。"""
    logger = get_logger()
    res = cfgmod.stage_resources(cfg, "align")
    index = cfgmod.resolve(cfgmod.get(cfg, "reference.genome_fasta"))
    hisat = which_or_die(cfgmod.get(cfg, "tools.hisat3n", "hisat-3n"))
    extra = list(cfgmod.get(cfg, "ngs.hisat3n.extra_args", []) or [])
    out_bam = os.path.join(outdir, sample + ".hisat-3n.bam")
    report = os.path.join(outdir, sample + ".hisat-3n.report.txt")
    log_path = os.path.join(log_dir, "align.log")
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    def build(threads):
        return ([hisat, "-x", index, "-U", umi_fq,
                 "--base-change", cfgmod.get(cfg, "ngs.hisat3n.base_change", "C,T")]
                + extra + ["-p", str(threads), "--summary-file", report])

    if is_done(log_dir, "align", out_bam):
        logger.info("   hisat-3n 已存在，跳过 %s", sample)
        return {"bam": out_bam, "report": report}
    threads = res["threads"]
    for attempt in (1, 2):
        with pool.acquire("%s:align" % sample, threads, res["mem_gb"]):
            logger.info("▶ hisat-3n %s（%d 线程）", sample, threads)
            import pysam
            with open(log_path, "wb") as err:
                proc = subprocess.Popen(build(threads), stdout=subprocess.PIPE, stderr=err)
                try:
                    annotator = XmAnnotator(index)
                    with pysam.AlignmentFile(proc.stdout, "r") as handle:
                        with pysam.AlignmentFile(out_bam, "wb", template=handle) as writer:
                            for read in handle:
                                writer.write(annotator.annotate(read))
                    annotator.close()
                finally:
                    proc.wait()
        if proc.returncode == 0:
            mark_done(log_dir, "align")
            logger.info("✔ hisat-3n %s", sample)
            return {"bam": out_bam, "report": report}
        # on failure, retry with fewer resources if the log mentions memory
        tail = open(log_path, encoding="utf-8", errors="ignore").read()[-2000:].lower()
        if attempt == 1 and ("memory" in tail or proc.returncode in (-9, 137)):
            threads = max(1, threads // 2)
            logger.warning("   ↻ hisat-3n 疑似内存不足，降到 %d 线程重试", threads)
            continue
        raise RuntimeError("hisat-3n 失败（%s），见 %s" % (sample, log_path))
