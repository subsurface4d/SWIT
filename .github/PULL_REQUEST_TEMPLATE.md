# Pull request

## Summary

<!-- What does this change and why? Link related issues. -->

## Type

- [ ] Bug fix
- [ ] New feature (operator / misfit / task / backend / …)
- [ ] Refactor (no behavior change)
- [ ] Documentation / tutorial
- [ ] Infrastructure (CI, packaging)

## Checklist

- [ ] `pre-commit run --all-files` passes (ruff lint + format)
- [ ] `pytest` passes locally
- [ ] New linear operators have a dot-product test; nonlinear ones a Jacobian test
- [ ] Public-API changes update `__all__` + surface snapshot + docs
- [ ] No numerical changes to `swit/physics` kernels or `swit/solver/optimizer`
      (or: maintainer sign-off + re-baselined regression locks are included)
