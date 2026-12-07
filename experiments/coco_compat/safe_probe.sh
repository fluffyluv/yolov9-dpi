#!/usr/bin/env bash
set -Eeuo pipefail
TASK=${TACHY_COMPAT_TEST_ROOT:-/home/dpi/npu_compat_test_20261207}
SDK=${TACHY_COMPAT_SDK_ROOT:-/home/dpi/tta_robocleaner}
MODE=${1:?control or candidate required}
[[ "$MODE" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
case "$MODE" in
  control_input_*) ARGS=(--model "$TASK/control_model.tachyrt" --input "$TASK/candidate/input_rgb.npy");;
  control|control_*) ARGS=(--model "$TASK/control_model.tachyrt");;
  candidate|candidate_*) ARGS=(--model "$TASK/candidate/model.tachyrt" --input "$TASK/candidate/input_rgb.npy" --reference "$TASK/candidate/gpu_reference.npz" --black-reference "$TASK/candidate/gpu_black_reference.npz");;
  *) exit 2;;
esac
[[ -r "${ARGS[1]}" ]]
[[ ! -e "$TASK/${MODE}_result" ]] || { echo 'Output already exists; preserve prior evidence.' >&2;exit 2; }
EXTRA_ARGS=()
if [[ ${TACHY_CLIENT_REORDER:-0} == 1 ]]; then EXTRA_ARGS+=(--client-reorder); fi
if [[ ${TACHY_DIRECT_SINGLE_OUTPUT:-0} == 1 ]]; then EXTRA_ARGS+=(--direct-single-output); fi
PROBE_SECONDS=180
if [[ ${TACHY_DUMP_SINGLE_CONV:-0} == 1 ]]; then
  EXTRA_ARGS+=(--dump-single-conv)
  PROBE_SECONDS=85
fi
if [[ -n ${TACHY_PROBE_TIMEOUT_SECONDS:-} ]]; then
  [[ "$TACHY_PROBE_TIMEOUT_SECONDS" =~ ^[0-9]{2,3}$ ]] &&
    ((10#$TACHY_PROBE_TIMEOUT_SECONDS >= 30 && 10#$TACHY_PROBE_TIMEOUT_SECONDS <= 300)) ||
    { echo 'Probe timeout must be 30–300 seconds.' >&2; exit 2; }
  PROBE_SECONDS=$((10#$TACHY_PROBE_TIMEOUT_SECONDS))
fi
if [[ ${TACHY_FIX_SPI_LAST_CHUNK:-0} == 1 ]]; then EXTRA_ARGS+=(--fix-spi-last-chunk); fi
if [[ ${TACHY_MEMORY_READBACK:-0} == 1 ]]; then EXTRA_ARGS+=(--memory-readback); fi
if [[ -n ${TACHY_ZERO_REPEATS:-} ]]; then EXTRA_ARGS+=(--zero-repeats "$TACHY_ZERO_REPEATS"); fi
if [[ -n ${TACHY_PROBE_BUFFERS:-} ]]; then EXTRA_ARGS+=(--buffers "$TACHY_PROBE_BUFFERS"); fi
if [[ -n ${TACHY_INPUT_SETTLE_MS:-} ]]; then EXTRA_ARGS+=(--input-settle-ms "$TACHY_INPUT_SETTLE_MS"); fi
if [[ -n ${TACHY_ALTERNATING_CYCLES:-} ]]; then EXTRA_ARGS+=(--alternating-cycles "$TACHY_ALTERNATING_CYCLES"); fi
if [[ -f "$TASK/candidate/alternate_rgb.npy" ]]; then
  EXTRA_ARGS+=(--alternate-input "$TASK/candidate/alternate_rgb.npy" --alternate-reference "$TASK/candidate/alternate_reference.npz")
fi
if [[ -f "$TASK/panel/manifest.json" ]]; then
  EXTRA_ARGS+=(--panel-manifest "$TASK/panel/manifest.json")
fi
if [[ "$MODE" == candidate_latency ]]; then
  EXTRA_ARGS+=(--device-latency-hz 297)
fi
cd "$SDK"
./bin/select_npu_bundle --verify
finish() {
  code=$?
  trap - EXIT
  set +e
  cd "$SDK"
  timeout 150s ./bin/run_bs_bringup > "$TASK/${MODE}_restore.log" 2>&1
  echo "$?" > "$TASK/${MODE}_restore.exit"
  exit "$code"
}
trap finish EXIT
python3 "$SDK/tools/npu_boot_state.py" --sdk-root "$SDK" --invalidate
PROBE_ENV=()
if [[ -d "$TASK/runtime_override" ]]; then
  PROBE_ENV=(env "PYTHONPATH=$TASK/runtime_override")
fi
sudo -n "${PROBE_ENV[@]}" timeout -k 5s "${PROBE_SECONDS}s" "$TASK/venv/bin/python" -u "$TASK/host_probe.py" \
  --firmware "$TASK/host_firmware" "${ARGS[@]}" --output "$TASK/${MODE}_result" --hard-exit-after-report "${EXTRA_ARGS[@]}"
