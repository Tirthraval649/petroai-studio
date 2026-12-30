## Summary
<!-- What changed and why? -->

## Verification Checklist
- [ ] `python test_formula_audit.py` passes (31+ tests)
- [ ] `python benchmark.py --model gbt --dataset volve --window 15 --run 1` runs cleanly
- [ ] No derived elastic moduli leak into sonic-synthesis features
- [ ] Model names accurately describe the implemented algorithm
- [ ] Calculated reference classes (`PRT_REF`) remain separated from discrete core-plug measurements
