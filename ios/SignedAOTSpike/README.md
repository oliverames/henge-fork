# Signed iOS AOT Framework Spike

Builds and verifies zero-JIT, zero-patching, immutable `PROT_READ | PROT_EXEC` ARM64 iOS frameworks ready to embed in the Henge iOS app and test on Chickadee with nothing attached (no debugger, no StikJIT, no `MAP_JIT`).

## Build & Verify on Mac

```bash
./ios/SignedAOTSpike/build_spike.sh
```

Outputs under `build/ios-spike/`:
- `HengeAOTSpikeSmall.framework` — 1-page real AOT module compiled by `build/henge_aot`.
- `HengeAOTSpike.framework` — scalable 200 MB real-scale signed iOS framework (`--size-mb 200` default) containing the 1-page runnable AOT module plus 200 MB of pure-instruction `__TEXT,__text`.
- `aot_ios.o` and `spike_harness_ios.o` — verified `iphoneos` arm64 builds of `core/aot.c` and the iOS test shim.

## Signing for Chickadee (once phone is free)

Pass your Apple Development identity and embed the framework in the app bundle under `Frameworks/`:

```bash
CODESIGN_IDENTITY="Apple Development: ..." ./ios/SignedAOTSpike/build_spike.sh --size-mb 200
```

Call `hv_aot_spike_run_ios("<app>/Frameworks/HengeAOTSpike.framework/HengeAOTSpike", buf, sizeof buf)` from the iOS app to verify `dlopen`, `VM_PROT_READ | VM_PROT_EXECUTE`, demand-paged RSS, zero-JIT AOT execution (`x0 == 0x1e8480`), and SMC hash-mismatch rejection.
