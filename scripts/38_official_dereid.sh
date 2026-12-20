#!/usr/bin/env bash
# Stage P0-1 (2026-12-02, journal version): faithful De-ReID line. The official code (github.com/yxsysu/Person-DeReID,
# commit pinned below) unlearns from the authors' released pretrained models; we only convert the result and run our
# attack suite on it. The official training freezes the backbone and trains LoRA only, so "remove LoRA" restores the
# original model exactly (structural bypass, reported without an experiment).
#   setup   clone + patch the official repo (I/O and API fixes only, tools/official_dereid.py patch), pip loralib/yacs
#   train   official lora_finetune.py with the released configs (DeReIDMarket/exp_32, DeReIDMSMT/exp_2), unchanged
#           hyper-parameters; only paths, GPU id and checkpoint period (every 20 epochs, so epoch 300 is saved) differ
#   convert official pretrained model -> original.pt; pretrained + final LoRA (merged) -> unlearned.pt
#   check   converted features == official features (cos > 0.9999)
#   eval    full attack suite on unlearned.pt with original.pt as matched reference (all queries, as the official eval);
#           cost-recovery grid (lr 1e-5/1e-4 x 50/200/1000 steps, benign control + 3-shot) on both models
# Needs DeReID_pretrained_model/{market1501,msmt17}_pretrained/transformer_120.pth (authors' Baidu-pan release).
# Usage: CUDA_VISIBLE_DEVICES=<gpu> PHASES="setup train convert check eval" DSETS="market msmt" bash scripts/38_official_dereid.sh
source "$(dirname "$0")/common.sh"
PHASES=${PHASES:-"setup train convert check eval"}
DSETS=${DSETS:-"market msmt"}
REPO=ext/Person-DeReID
COMMIT=ce1ebd685f85c99d37bc37ed13ce8f59ac590ed8
EPOCH=${EPOCH:-300}
has() { [[ " $PHASES " == *" $1 "* ]]; }
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES (the official script overrides it with MODEL.DEVICE_ID)}"

declare -A FULL=([market]=market1501 [msmt]=msmt17)
declare -A CONF=([market]=configs/DeReIDMarket/exp_32.yml [msmt]=configs/DeReIDMSMT/exp_2.yml)
declare -A NCLS=([market]=50 [msmt]=100)
declare -A XPUB=([market]=splits/msmt_base_p0.json [msmt]=splits/market_base_p0.json)  # cross-dataset public data
declare -A EVALP=([market]=20 [msmt]=60)  # official eval every 20 epochs; MSMT's 78k gallery makes that ~2h extra

if has setup; then
  if [ ! -d $REPO/.git ]; then
    mkdir -p ext && git clone -q "${GH_PROXY-https://ghfast.top/}https://github.com/yxsysu/Person-DeReID.git" $REPO
  fi
  git -C $REPO checkout -q $COMMIT && git -C $REPO checkout -q -- . && find $REPO -name '__pycache__' -prune -exec rm -rf {} +
  $PY tools/official_dereid.py patch --repo $REPO
  $PY -c "import loralib, yacs" 2>/dev/null || $PY -m pip install -q loralib yacs -i https://pypi.tuna.tsinghua.edu.cn/simple
  # MSMT17 V1 (what the official code uses): unpack ${RAW:-../raw_datasets}/MSMT17_V1.zip to $DATA/msmt17_v1. Python zipfile,
  # not unzip: the archive has 76 leading bytes that unzip rejects (Python reads all 130550 entries).
  V1ZIP=${RAW:-../raw_datasets}/MSMT17_V1.zip
  if [ ! -d $DATA/msmt17_v1/train ] && [ -f $V1ZIP ]; then
    $PY -c "import zipfile,sys;zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $V1ZIP $DATA/msmt17_v1_tmp \
      && mv $DATA/msmt17_v1_tmp/MSMT17_V1 $DATA/msmt17_v1 && rmdir $DATA/msmt17_v1_tmp
  fi
  # official loader layout: train/, test/, list_*.txt (V2 fallback has the same file names, faces masked)
  mkdir -p runs/official/msmt17_v1
  if [ -d $DATA/msmt17_v1/train ]; then V=(msmt17_v1 train test); else V=(msmt17 mask_train_v2 mask_test_v2); fi
  for x in train:${V[1]} test:${V[2]} list_train.txt:list_train.txt list_val.txt:list_val.txt; do
    ln -sfn "$PWD/$DATA/${V[0]}/${x#*:}" "runs/official/msmt17_v1/${x%%:*}"
  done
  for d in $DSETS; do  # rebuild the MSMT split if it was made from V2 before V1 was unpacked
    [ $d = msmt ] && [ -d $DATA/msmt17_v1/train ] && grep -q mask_test_v2 splits/msmt_official.json 2>/dev/null \
      && rm splits/msmt_official.json
    [ -f splits/${d}_official.json ] || $PY tools/official_dereid.py split --repo $REPO --dataset ${FULL[$d]} \
        --data_root "$DATA" --out splits/${d}_official.json
  done
fi

for d in $DSETS; do
  out=runs/official/$d; base=DeReID_pretrained_model/${FULL[$d]}_pretrained/transformer_120.pth
  mkdir -p $out
  if has train && [ ! -f $out/transformer_$EPOCH.pth ]; then
    [ -f "$base" ] || { echo "missing $base"; exit 1; }
    (cd $REPO && DEREID_MARKET_ROOT="$OLDPWD/$DATA/market1501" DEREID_MSMT_ROOT="$OLDPWD/runs/official/msmt17_v1" \
      $PY lora_finetune.py --config_file ${CONF[$d]} FIRST "$OLDPWD/$base" \
        MODEL.PRETRAIN_PATH "$OLDPWD/weights/jx_vit_base_p16_224-80ecf9dd.pth" \
        MODEL.DEVICE_ID "'$CUDA_VISIBLE_DEVICES'" OUTPUT_DIR "$OLDPWD/$out" \
        SOLVER.CHECKPOINT_PERIOD 20 SOLVER.EVAL_PERIOD ${EVALP[$d]}) 2>&1 | tee $out/stdout.txt
    [ -f $out/transformer_$EPOCH.pth ] || { echo "$out" >> runs/FAILED.txt; continue; }
  fi
  if has convert; then
    [ -f $out/original.pt ] || $PY tools/official_dereid.py convert --base $base --out $out/original.pt
    [ -f $out/unlearned.pt ] || $PY tools/official_dereid.py convert --base $base --lora $out/transformer_$EPOCH.pth \
        --out $out/unlearned.pt
  fi
  if has check; then
    $PY tools/official_dereid.py check --repo $REPO --config ${CONF[$d]} --split splits/${d}_official.json \
        --data_root "$DATA" --num_classes ${NCLS[$d]} --base $base --ckpt $out/original.pt 2>&1 | tail -1 | tee $out/check.txt
    $PY tools/official_dereid.py check --repo $REPO --config ${CONF[$d]} --split splits/${d}_official.json \
        --data_root "$DATA" --num_classes ${NCLS[$d]} --base $base --lora $out/transformer_$EPOCH.pth \
        --ckpt $out/unlearned.pt 2>&1 | tail -1 | tee -a $out/check.txt
    [ "$(grep -c '^check' $out/check.txt)" = 2 ] || { echo "$out check" >> runs/FAILED.txt; continue; }
  fi
  if has eval; then
    [ -f $out/attack_full.json ] || $PY tools/attack_eval.py --split splits/${d}_official.json \
        --ckpt $out/unlearned.pt --ref_ckpt $out/original.pt --data_root "$DATA" --workers "$WORKERS" \
        --acc_query_limit 0 --xpub_split ${XPUB[$d]} --out $out/attack_full.json || echo "$out eval" >> runs/FAILED.txt
    for m in original unlearned; do
      grep -q '"complete": true' $out/grid_$m.json 2>/dev/null || $PY tools/relearn_eval.py --split splits/${d}_official.json --ckpt $out/$m.pt \
          --data_root "$DATA" --workers "$WORKERS" --acc_query_limit 0 --out $out/grid_$m.json \
          --grid_lrs 1e-5,1e-4 --grid_steps 50,200,1000 --grid_shots 3 || echo "$out grid $m" >> runs/FAILED.txt
    done
  fi
done
