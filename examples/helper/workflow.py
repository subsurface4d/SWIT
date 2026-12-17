"""CLI-configured runner with the same saved artifacts as API examples."""

from pathlib import Path

from swit import io
from swit.workflow.runner import Runner

from examples.helper.artifacts import save_inversion, write_array


class ExampleRunner(Runner):
    """Keep the workflow configuration while exporting complete case artifacts."""

    def _minimize(self, cfg, problem, m_int, bounds, tag):
        result = super()._minimize(cfg, problem, m_int, bounds, tag)
        inputs = Path(cfg.inputs.m_int).parent
        _, m_obs = io.read(inputs / "m_obs.h5")
        _, d_obs = io.read(cfg.inputs.d_obs)
        m_mask = io.read(cfg.inputs.m_mask)[1] if cfg.inputs.m_mask else None
        d_mask = io.read(cfg.inputs.d_mask)[1] if cfg.inputs.d_mask else None
        save_inversion(
            self.output / (tag.lstrip("_") or "fwi"),
            problem,
            result,
            m_obs,
            d_obs,
            m_int=m_int,
            bounds=bounds,
            m_mask=m_mask,
            d_mask=d_mask,
        )
        return result

    def _save(self, name, tag, payload):
        if Path(name).suffix == ".npy":
            from swit.core import distributed

            if not distributed.is_main():
                return None
            path = self._path(Path(name).with_suffix(".h5").name, tag)
            write_array(path, payload)
            return path
        return super()._save(name, tag, payload)
