from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional

from Analyzer.Analyzer import Analyzer, AnalysisResult, AnalyzerError


class GhidraAnalyzer(Analyzer):
    
    def __init__(
        self,
        headless_path: Optional[str] = None,
        script_path: Optional[str] = None,
        tmp_dir: Optional[str] = None,
        cache_dir: Optional[str] = None,
        java_opts: Optional[str] = None,
        extra_env: Optional[Dict[str, str]] = None,
        keep_project: bool = False,
        library: Optional[str] = None,
        export_names: tuple[str, ...] = (),
        direct_calls_from: Optional[str] = None,
        graph_only: bool = False,
        include_direct_calls: bool = False,
    ) -> None:
        if graph_only and include_direct_calls:
            raise ValueError("Choose either graph_only or include_direct_calls")
        self.include_direct_calls = include_direct_calls
        self.headless_path = self._resolve_headless(headless_path)
        self.script_path = self._resolve_script(script_path)
        root = Path(__file__).resolve().parent.parent
        self.tmp_dir = Path(tmp_dir).expanduser().resolve() if tmp_dir else (root / "ghidra_tmp").resolve()
        self.cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir else (root / "ghidra_cache").resolve()
        self.java_opts = java_opts or (f"-Djava.io.tmpdir={self.tmp_dir}" if self.tmp_dir else None)
        self.extra_env = extra_env or {}
        self.keep_project = keep_project
        self.library = library
        self.export_names = export_names
        self.direct_calls_from = direct_calls_from
        self.graph_only = graph_only

    def analyze(self, binary_path: str, output_path: str, timeout: Optional[int] = None) -> AnalysisResult:
        bin_path = Path(binary_path).expanduser().resolve()
        if not bin_path.exists():
            raise AnalyzerError(f"Ghidra Analyzer: Binary not found: {bin_path}")

        script = self.script_path
        if not script.exists():
            raise AnalyzerError(f"Ghidra Analyzer: Export script missing: {script}")

        output = Path(output_path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        if self.tmp_dir:
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
            env["TMP"] = str(self.tmp_dir)
            env["TMPDIR"] = str(self.tmp_dir)
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            env["CACHE"] = str(self.cache_dir)
            env["GHIDRA_CACHE_DIR"] = str(self.cache_dir)
        if self.java_opts:
            env["JAVA_TOOL_OPTIONS"] = self.java_opts
        env.update(self.extra_env)

        proj_parent = Path(tempfile.mkdtemp(prefix="ghidra_proj_parent_", dir=str(self.tmp_dir))).resolve()

        project_name = bin_path.stem
        cmd = [
            str(self.headless_path),
            str(proj_parent),
            project_name,
            "-import",
            str(bin_path),
            "-scriptPath",
            str(script.parent),
            "-postScript",
            str(script),
            str(output),
        ]
        if self.library or self.export_names or self.direct_calls_from or self.graph_only or self.include_direct_calls:
            cmd.append(self.library or "unknown")
            if self.graph_only:
                cmd.append("--graph-only")
            elif self.include_direct_calls:
                cmd.append("--include-direct-calls")
            cmd.extend(self.export_names)
            if self.direct_calls_from:
                cmd.append(f"--direct-calls-from={self.direct_calls_from}")
        cmd.extend(["-overwrite", "-deleteProject"])

        stdout = ""
        stderr = ""
        try:
            completed = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
            stdout = completed.stdout or ""
            stderr = completed.stderr or ""
        except subprocess.TimeoutExpired as exc:
            raise AnalyzerError(f"Ghidra Analyzer: Headless timed out after {timeout}s") from exc
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or "").strip()
            stdout = (exc.stdout or "").strip()
            msg = (
                "Ghidra Analyzer: Headless failed "
                f"(code {exc.returncode}).\nCMD: {' '.join(cmd)}\n"
                f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
            )
            raise AnalyzerError(msg) from exc
        finally:
            if not self.keep_project:
                shutil.rmtree(proj_parent, ignore_errors=True)

        if not output.exists():
            raise AnalyzerError(
                "Ghidra Analyzer: Headless completed but pseudo JSON was not created.\n"
                f"CMD: {' '.join(cmd)}\n"
                f"EXPECTED: {output}\n"
                f"STDOUT:\n{stdout.strip()}\nSTDERR:\n{stderr.strip()}"
            )

        return AnalysisResult(
            pseudo_path=str(output),
            tool="ghidra",
            metadata={"binary": str(bin_path)},
        )

    def _resolve_headless(self, override: Optional[str]) -> Path:
        if override:
            return Path(override).expanduser()
        env_path = os.environ.get("GHIDRA_HEADLESS")
        if env_path:
            return Path(env_path).expanduser()
        install_dir = os.environ.get("GHIDRA_INSTALL_DIR")
        if install_dir:
            return Path(install_dir).expanduser() / "support" / "analyzeHeadless"
        path_match = shutil.which("analyzeHeadless")
        if path_match:
            return Path(path_match)
        snap_support_paths = sorted(Path("/snap/ghidra").glob("*/ghidra_*_PUBLIC/support/analyzeHeadless"))
        if snap_support_paths:
            return snap_support_paths[-1]
        snap_path = Path("/snap/bin/ghidra.analyzeHeadless")
        if snap_path.exists():
            return snap_path
        return Path("analyzeHeadless")

    def _resolve_script(self, override: Optional[str]) -> Path:
        if override:
            return Path(override).expanduser().resolve()
        return (Path(__file__).resolve().parent / "ExportPseudo.java").resolve()
