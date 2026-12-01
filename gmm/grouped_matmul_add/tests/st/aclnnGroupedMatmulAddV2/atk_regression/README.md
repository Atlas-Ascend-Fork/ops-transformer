# GroupedMatmulAddV2 accuracy regression

The FP16 and BF16 cases use reproducible random inputs to check the original GroupedMatmulAddV2 path. From this directory, run each configuration with its matching input dtype in an ATK environment configured for the target operator package.

```bash
for dtype in fp16 bf16; do
    GMM_ATK_INPUT_DTYPE="$dtype" atk aclnn "legacy_${dtype}_dual.json" \
        --task accuracy --compare-backend npu --compare-devices 0 --devices 0 \
        --concurrency 1 --timeout 180 -p executor_dual_random.py -o "results/$dtype"
done
```
