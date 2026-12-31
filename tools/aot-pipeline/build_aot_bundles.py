#!/usr/bin/env python3
"""Build hot-ranked signed AOT frameworks (iOS arm64 or macOS arm64) from captured manifests."""
import argparse
import concurrent.futures
import glob
import json
import os
import plistlib
import shutil
import subprocess
import time


def write_fw_plist(fw_dir: str, name: str, bundle_prefix: str, sdk: str):
    plist = {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleExecutable": name,
        "CFBundleIdentifier": f"{bundle_prefix}.aot.{name}",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": name,
        "CFBundlePackageType": "FMWK",
        "CFBundleShortVersionString": "1.0",
        "CFBundleVersion": "1",
        "CFBundleSupportedPlatforms": ["iPhoneOS" if sdk == "iphoneos" else "MacOSX"],
        "MinimumOSVersion": "17.0" if sdk == "iphoneos" else "14.0",
    }
    with open(os.path.join(fw_dir, "Info.plist"), "wb") as f:
        plistlib.dump(plist, f)


def main():
    ap = argparse.ArgumentParser(description="Build signed HengeAOT*.framework bundles.")
    ap.add_argument("--henge-aot", required=True, help="Path to build/henge_aot binary")
    ap.add_argument("--sc-manifests", required=True, help="Glob for shared-cache .manifest files")
    ap.add_argument("--pic-manifests", required=True, help="Glob for ASLR PIC .manifest files")
    ap.add_argument("--kern-manifest", required=True, help="Path to EL1 kernel .manifest file")
    ap.add_argument("--llint-manifest", default="", help="Optional path to JSC LLInt .manifest file")
    ap.add_argument("--hle-rules", default="", help="Optional EL0 HLE rules file")
    ap.add_argument("--kern-hle-rules", default="", help="Optional EL1 kernel HLE rules file")
    ap.add_argument("--hot-json", default="", help="Optional hot-ranked page JSON ({sc: [...], pic: [...]})")
    ap.add_argument("--sc-shift", type=lambda s: int(s, 0), default=0, help="Signed shared-cache VA shift")
    ap.add_argument("--kern-shift", type=lambda s: int(s, 0), default=0, help="Signed kernel VA shift")
    ap.add_argument("--max-sc", type=int, default=16500, help="Max shared-cache pages to compile")
    ap.add_argument("--max-pic", type=int, default=2400, help="Max ASLR PIC pages to compile")
    ap.add_argument("--sc-shard-size", type=int, default=1100, help="Pages per HengeAOTSC* framework")
    ap.add_argument("--pic-shard-size", type=int, default=1200, help="Pages per HengeAOTPIC* framework")
    ap.add_argument("--win-bits", type=int, default=8, help="win1 range mode (8=[4,12GB) for iOS, 34=16GB for Mac)")
    ap.add_argument("--llint-range", default="", help="Unshifted JSC LLInt lo:hi hex VA range (e.g. 0x1a7010000:0x1a703c000)")
    ap.add_argument("--sdk", default="iphoneos", choices=["iphoneos", "macosx"])
    ap.add_argument("--bundle-prefix", default="com.example.henge", help="Reverse-DNS bundle ID prefix")
    ap.add_argument("--jobs", type=int, default=6, help="Parallel henge_aot compiler workers")
    ap.add_argument("--out-dir", required=True, help="Output directory for HengeAOT*.framework bundles")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    tmp_mf = out_dir + ".manifests"
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(tmp_mf, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(tmp_mf, exist_ok=True)

    hot_sc_vas, hot_pic_vas = [], []
    if args.hot_json and os.path.exists(args.hot_json):
        with open(args.hot_json) as f:
            hot = json.load(f)
        hot_sc_vas = [int(x[0], 0) for x in hot.get("sc", [])]
        hot_pic_vas = [int(x[0], 0) for x in hot.get("pic", [])]

    sc_lines_by_va = {}
    sc_order = []
    for p in sorted(glob.glob(args.sc_manifests)):
        with open(p) as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                va = int(s.split()[0], 0)
                if va not in sc_lines_by_va:
                    sc_lines_by_va[va] = []
                    sc_order.append(va)
                sc_lines_by_va[va].append(s)

    hle_vas = set()
    if args.hle_rules and os.path.exists(args.hle_rules):
        with open(args.hle_rules) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 4:
                    hle_vas.add(int(parts[3], 0) & ~0x3FFF)

    llint_vas = set()
    if args.llint_range and ":" in args.llint_range:
        llo, lhi = (int(x, 0) for x in args.llint_range.split(":", 1))
        for va in range(llo, lhi, 0x4000):
            llint_vas.add(va)

    selected_sc = []
    seen_lines = set()

    def add_va(va):
        if va in llint_vas:
            return
        for s in sc_lines_by_va.get(va, []):
            if s not in seen_lines:
                seen_lines.add(s)
                selected_sc.append(s)

    for va in sorted(hle_vas):
        add_va(va)
    for va in hot_sc_vas:
        add_va(va)
    for va in sc_order:
        if len(selected_sc) >= args.max_sc:
            break
        add_va(va)
    selected_sc = selected_sc[: args.max_sc]
    selected_sc.sort(key=lambda s: int(s.split()[0], 0))

    pic_by_va = {}
    pic_order = []
    for p in sorted(glob.glob(args.pic_manifests)):
        with open(p) as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                va = int(s.split()[0], 0)
                if va not in pic_by_va:
                    pic_by_va[va] = []
                    pic_order.append(va)
                pic_by_va[va].append(s)

    selected_pic = []
    seen_pic = set()
    for va in hot_pic_vas + pic_order:
        if len(selected_pic) >= args.max_pic:
            break
        for s in pic_by_va.get(va, []):
            if s not in seen_pic:
                seen_pic.add(s)
                selected_pic.append(s)
                if len(selected_pic) >= args.max_pic:
                    break

    print(
        f"Selected pages: sc={len(selected_sc)} (hot={len(hot_sc_vas)}), "
        f"pic={len(selected_pic)} (hot={len(hot_pic_vas)}) | "
        f"sc_shift={hex(args.sc_shift)} kern_shift={hex(args.kern_shift)}",
        flush=True,
    )

    jobs = []
    hle_args = ["--hle", args.hle_rules] if (args.hle_rules and os.path.exists(args.hle_rules)) else []
    khle_args = ["--hle", args.kern_hle_rules] if (args.kern_hle_rules and os.path.exists(args.kern_hle_rules)) else []

    def add_fw_job(name, mf_path, extra_args):
        fw_dir = os.path.join(out_dir, f"{name}.framework")
        os.makedirs(fw_dir, exist_ok=True)
        write_fw_plist(fw_dir, name, args.bundle_prefix, args.sdk)
        bin_path = os.path.join(fw_dir, name)
        cmd = [
            args.henge_aot,
            "--manifest",
            mf_path,
            "--sdk",
            args.sdk,
            "--min-os",
            "17.0" if args.sdk == "iphoneos" else "14.0",
            "--install-name",
            f"@rpath/{name}.framework/{name}",
            "--out-dylib",
            bin_path,
            "--stats",
        ] + extra_args
        jobs.append((name, cmd, bin_path))

    # 1. Kernel framework
    add_fw_job("HengeAOTKern", args.kern_manifest, ["--mem", "swtlb", "--va-shift", hex(args.kern_shift)] + khle_args)

    # 2. Dedicated JSC LLInt framework (direct BR x17 jump table)
    if args.llint_manifest and os.path.exists(args.llint_manifest) and args.llint_range:
        add_fw_job(
            "HengeAOTLLInt",
            args.llint_manifest,
            [
                "--mem",
                "win1",
                "--win-bits",
                str(args.win_bits),
                "--llint-range",
                args.llint_range,
                "--va-shift",
                hex(args.sc_shift),
            ]
            + hle_args,
        )

    # 3. Shared-cache frameworks
    for idx in range(0, len(selected_sc), args.sc_shard_size):
        si = idx // args.sc_shard_size
        mf_path = os.path.join(tmp_mf, f"sc_{si}.manifest")
        with open(mf_path, "w") as f:
            for s in selected_sc[idx : idx + args.sc_shard_size]:
                f.write(s + "\n")
        add_fw_job(
            f"HengeAOTSC{si}",
            mf_path,
            [
                "--mem",
                "win1",
                "--win-bits",
                str(args.win_bits),
                "--no-el0-cross-page",
                "--va-shift",
                hex(args.sc_shift),
            ]
            + hle_args,
        )

    # 4. ASLR PIC frameworks
    for idx in range(0, len(selected_pic), args.pic_shard_size):
        pi = idx // args.pic_shard_size
        mf_path = os.path.join(tmp_mf, f"pic_{pi}.manifest")
        with open(mf_path, "w") as f:
            for s in selected_pic[idx : idx + args.pic_shard_size]:
                f.write(s + "\n")
        add_fw_job(
            f"HengeAOTPIC{pi}",
            mf_path,
            ["--mem", "win1", "--win-bits", str(args.win_bits), "--pic"] + hle_args,
        )

    t0 = time.time()

    def run_job(item):
        name, cmd, bin_path = item
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{name} failed:\n{r.stderr}\n{r.stdout}")
        return name, r.stdout.strip(), os.path.getsize(bin_path)

    tot = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for name, out_s, sz in ex.map(run_job, jobs):
            tot += sz
            print(f"  [{name:14s}] {sz/1e6:6.1f} MB | {out_s}", flush=True)
    print(f"Built {len(jobs)} signed frameworks in {time.time()-t0:.1f}s | total={tot/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
