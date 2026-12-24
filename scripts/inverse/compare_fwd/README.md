Run this command 

```{bash}
python scripts/inverse/compare_fwd/run_alternative_surrogates.py paths.perturbation_prediction_path="/lustre/groups/ml01/workspace/lorenzo.consoli/projects/SFC_cambridge/output/checkpoints/conditional_model/flow_matching/2026-02-11_20-04-08/neat-violet-213_FlowMatching.pkl" +paths.lin_model_dir="/lustre/groups/ml01/workspace/lorenzo.consoli/projects/SFC_cambridge/output/checkpoints/fwd_lin/2026-12-24_16-46-13_865df95b" +paths.output_dir="/lustre/groups/ml01/workspace/lorenzo.consoli/projects/SFC_cambridge/output/inverse/fwd_comparison" 2>&1 | tee run_inv_fwalt.log
```
