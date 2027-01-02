set -euo pipefail
cd "$GITHUB_WORKSPACE"

# === block 1 ===
  [ -d "$DEVELOPER_DIR" ] || { echo "Missing pinned Xcode: $DEVELOPER_DIR"; ls -d /Applications/Xcode*.app; exit 1; }
  xcodebuild -version
  xcrun -f coremlcompiler
  python3 -c "import base64,gzip,hashlib; s=''.join(open('motion-mac-v3-test.patch.gz.b64').read().split()); assert s.count('jVyr3fRA4TBjBjWBTW1xyuVUvdYodpj')==1; s=s.replace('jVyr3fRA4TBjBjWBTW1xyuVUvdYodpj','jVyr3fRA4TBjBjWEbTW1xyuVUvdYodpj',1); assert s.count('2PArXSBfmrcOsGDhML1NY1RnmyMEcI+')==1; s=s.replace('2PArXSBfmrcOsGDhML1NY1RnmyMEcI+','2PArXSBfmrcOsGDiML1NY1RnmyMEcI+',1); b=gzip.decompress(base64.b64decode(s)); assert hashlib.sha256(b).hexdigest()=='6baa7814d727c4ad8242305e80dd6892e880d73fc5b54242476b5a7dfbbfc018'; open('motion-mac.patch','wb').write(b); print('Base patch sha256 OK', len(b))"

# === block 2 ===
  set -euo pipefail
  git clone https://github.com/Wow-CaiCai/Coda.git src
  git -C src checkout 1e8deb626ff2b2d270bd967a2a9e1c8f674b8c4c
  git -C src apply --check motion-mac.patch
  git -C src apply motion-mac.patch
  python3 -c "p='src/Sources/Coda/Core/Storage/SettingsManager.swift'; s=open(p).read(); old='            defaults.set(0.35, forKey: \"autoMix.minimumAnalysisConfidence\")\n        }'; new='            defaults.set(0.35, forKey: \"autoMix.minimumAnalysisConfidence\")\n            let prefs = AutoMixPreferences.shared\n            prefs.transitionBars = .four\n            prefs.skipsQuietOpening = true\n            prefs.minimumAnalysisConfidence = 0.35\n        }'; assert s.count(old)==1; open(p,'w').write(s.replace(old,new,1)); print('SettingsManager patched')"
  python3 -c "p='src/Sources/Coda/Core/Player/AutoMix/BeatThisFeatureExtractor.swift'; s=open(p).read(); old1='            let enorm = 2.0 / (f2 - f0)\n            var bandBins: [WeightedBin] = []\n            for bin in 0..<Self.fftBinCount {\n                let freq = allFreqs[bin]\n                let lower = (freq - f0) / (f1 - f0)\n                let upper = (f2 - freq) / (f2 - f1)\n                let w = max(0.0, min(lower, upper)) * enorm'; new1='            var bandBins: [WeightedBin] = []\n            for bin in 0..<Self.fftBinCount {\n                let freq = allFreqs[bin]\n                let lower = (freq - f0) / (f1 - f0)\n                let upper = (f2 - freq) / (f2 - f1)\n                // torchaudio melscale_fbanks default norm=None: triangle peak height is 1.0 (no area norm)\n                let w = max(0.0, min(lower, upper))'; assert s.count(old1)==1; s=s.replace(old1,new1,1); old2='        // vDSP packed real FFT output is 2x the DFT magnitude; scale by 0.5 to match torch.stft.\n        var scale: Float = 0.5'; new2='        // vDSP packed real FFT output is 2x the DFT magnitude (scale by 0.5);\n        // torchaudio normalized=\"frame_length\" maps to torch.stft(normalized=True) -> divide by sqrt(1024)=32.\n        // Combined factor = 0.5 / 32 = 1/64.\n        var scale: Float = 0.5 / 32.0'; assert s.count(old2)==1; s=s.replace(old2,new2,1); open(p,'w').write(s); print('BeatThisFeatureExtractor patched')"
  python3 -c "p='src/Sources/Coda/Core/Player/AutoMix/BeatThisModelAnalyzer.swift'; s=open(p).read(); old='        var foundURL: URL?\n        for name in candidates {\n            if let url = bundle.url(forResource: name, withExtension: \"mlmodelc\", subdirectory: \"BeatNet\")\n                ?? bundle.url(forResource: name, withExtension: \"mlmodelc\") {\n                foundURL = url\n                break\n            }\n        }'; new='        var foundURL: URL?\n        for name in candidates {\n            for ext in [\"mlmodelc\", \"mlpackage\"] {\n                if let url = bundle.url(forResource: name, withExtension: ext, subdirectory: \"BeatNet\")\n                    ?? bundle.url(forResource: name, withExtension: ext) {\n                    foundURL = url\n                    break\n                }\n            }\n            if foundURL != nil { break }\n        }'; assert s.count(old)==1; open(p,'w').write(s.replace(old,new,1)); print('BeatThisModelAnalyzer patched')"
  python3 -c "import hashlib; checks=[('src/Sources/Coda/Core/Storage/SettingsManager.swift','bbd082adf179f8c212a51e74b3b706d4aba0f93dae72ebc7a45abbb3bbcb0954'),('src/Sources/Coda/Core/Player/AutoMix/BeatThisFeatureExtractor.swift','74618463817de36061e52a0614392078395e172b899f73ea2a0819dbde638387'),('src/Sources/Coda/Core/Player/AutoMix/BeatThisModelAnalyzer.swift','b6cb746812bafd64198fe9631bd798ddc3bae0e353fe5b00959f6b4b16a09170')]; [(lambda h,exp,rel: (_ for _ in ()).throw(AssertionError(f'SHA mismatch {rel}: {h}')) if h!=exp else print('SHA OK',rel))((hashlib.sha256(open(rel,'rb').read()).hexdigest()),exp,rel) for rel,exp in checks]"

git -C src apply --check coda-mv-first-packet.patch
git -C src apply coda-mv-first-packet.patch
echo "MV first packet applied"

# === block 3 ===
  set -euo pipefail
  git clone --depth 1 --branch artifacts-model-linux "https://x-access-token:${{ secrets.GITHUB_TOKEN }}@github.com/${{ github.repository }}.git" art_model
  mkdir -p model_unzip model_compiled
  unzip -q art_model/BeatThisSmall0-mlpackage.zip -d model_unzip
  xcrun coremlcompiler compile model_unzip/BeatThisSmall0.mlpackage model_compiled
  ls -la model_compiled
  test -d model_compiled/BeatThisSmall0.mlmodelc
  cp -R model_compiled/BeatThisSmall0.mlmodelc src/Sources/Coda/Core/Player/AutoMix/BeatNet/
  ls -la src/Sources/Coda/Core/Player/AutoMix/BeatNet/

# === block 4 ===
(cd src &&   set -o pipefail
  ARCHES="arm64 x86_64" Scripts/build-app.sh release 2>&1 | tee "$GITHUB_WORKSPACE/build.log")

# === block 5 ===
  set -euo pipefail
  lipo -info src/.build/app/Coda.app/Contents/MacOS/Coda
  find src/.build/app/Coda.app -name "BeatThisSmall0.mlmodelc" -print | grep -q "BeatThisSmall0.mlmodelc"
  find src/.build/app/Coda.app -maxdepth 5 -type d -name "*.mlmodelc" -print
  codesign -dv src/.build/app/Coda.app 2>&1 | head -n 10 || true
  ditto -c -k --keepParent src/.build/app/Coda.app Coda-mac-mv-first-packet.zip
  ls -lh Coda-mac-mv-first-packet.zip

# === block 6 ===
  set -euo pipefail
  mkdir -p out_stage
  for f in Coda-mac-mv-first-packet.zip build.log; do
    if [ -f "$f" ]; then cp "$f" out_stage/; fi
  done
  {
    echo "run_id=${{ github.run_id }}"
    echo "job_status=${{ job.status }}"
    echo "updated_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    ls -lh out_stage
  } > out_stage/status.txt
  BRANCH="artifacts-mv"
  WORK="/tmp/art-release"
  rm -rf "$WORK"
  AUTH_URL="https://x-access-token:${{ secrets.GITHUB_TOKEN }}@github.com/${{ github.repository }}.git"
  if git ls-remote --exit-code --heads "$AUTH_URL" "$BRANCH" >/dev/null 2>&1; then
    git clone --depth 1 --branch "$BRANCH" "$AUTH_URL" "$WORK"
  else
    mkdir -p "$WORK"
    git -C "$WORK" init
    git -C "$WORK" checkout --orphan "$BRANCH"
    git -C "$WORK" remote add origin "$AUTH_URL"
  fi
  find "$WORK" -mindepth 1 -maxdepth 1 ! -name '.git' -exec rm -rf {} +
  cp -R out_stage/. "$WORK/"
  git -C "$WORK" config user.name "github-actions[bot]"
  git -C "$WORK" config user.email "github-actions[bot]@users.noreply.github.com"
  git -C "$WORK" add -A
  git -C "$WORK" commit -m "update ${BRANCH} run ${{ github.run_id }}" || true
  git -C "$WORK" push --force origin "HEAD:${BRANCH}"
