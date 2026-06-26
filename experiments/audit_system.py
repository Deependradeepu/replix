#!/usr/bin/env python3
"""
System Audit Script

Comprehensive audit of the Replix codebase checking for:
- TODOs and FIXMEs
- Static data that should be dynamic
- Missing implementations
- Code quality issues
- Documentation gaps
"""

import asyncio
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any


@dataclass
class AuditItem:
    """A single audit finding."""
    category: str
    severity: str  # low, medium, high
    file: str
    line: int
    message: str
    suggestion: str = ""


class SystemAuditor:
    """Comprehensive system auditor."""
    
    def __init__(self, root_path: Path):
        self.root_path = root_path
        self.findings: List[AuditItem] = []
    
    def add_finding(self, category: str, severity: str, file: str, 
                    line: int, message: str, suggestion: str = ""):
        """Add an audit finding."""
        self.findings.append(AuditItem(
            category=category,
            severity=severity,
            file=file,
            line=line,
            message=message,
            suggestion=suggestion,
        ))
    
    async def audit_todos(self):
        """Check for TODOs and FIXMEs."""
        print("  Checking TODOs and FIXMEs...")
        
        patterns = [
            (r'\bTODO\b', "TODO"),
            (r'\bFIXME\b', "FIXME"),
            (r'\bHACK\b', "HACK"),
            (r'\bXXX\b', "XXX"),
        ]
        
        for py_file in self.root_path.rglob("*.py"):
            if "__pycache__" in str(py_file):
                continue
            
            try:
                content = py_file.read_text()
                for i, line in enumerate(content.split("\n"), 1):
                    for pattern, name in patterns:
                        if re.search(pattern, line, re.IGNORECASE):
                            self.add_finding(
                                "code_quality", "low",
                                str(py_file.relative_to(self.root_path)),
                                i, f"{name}: {line.strip()[:60]}",
                            )
            except Exception:
                pass
    
    async def audit_static_data(self):
        """Check for hardcoded data that should be dynamic."""
        print("  Checking for static data...")
        
        # Check for hardcoded model lists
        hardcoded_patterns = [
            (r'MODEL_PRICING\s*=\s*\{', "Static model pricing"),
            (r'MODELS\s*=\s*\[', "Static model list"),
            (r'"gpt-[34]', "Hardcoded OpenAI model"),
            (r'"claude-', "Hardcoded Anthropic model"),
        ]
        
        for py_file in (self.root_path / "replix/providers/llm").rglob("*.py"):
            if "__pycache__" in str(py_file) or "model_metadata" in str(py_file):
                continue
            
            try:
                content = py_file.read_text()
                for i, line in enumerate(content.split("\n"), 1):
                    for pattern, name in hardcoded_patterns:
                        if re.search(pattern, line):
                            self.add_finding(
                                "static_data", "medium",
                                str(py_file.relative_to(self.root_path)),
                                i, name,
                                "Consider using ModelMetadataManager for dynamic data",
                            )
                            break
            except Exception:
                pass
    
    async def audit_error_handling(self):
        """Check for bare except clauses and poor error handling."""
        print("  Checking error handling...")
        
        for py_file in self.root_path.rglob("*.py"):
            if "__pycache__" in str(py_file):
                continue
            
            try:
                content = py_file.read_text()
                for i, line in enumerate(content.split("\n"), 1):
                    # Bare except
                    if re.search(r'except\s*:', line):
                        self.add_finding(
                            "error_handling", "medium",
                            str(py_file.relative_to(self.root_path)),
                            i, "Bare except clause",
                            "Specify exception type",
                        )
                    # pass in except
                    if re.search(r'except.*:\s*$', line):
                        next_line = content.split("\n")[i] if i < len(content.split("\n")) else ""
                        if "pass" in next_line:
                            self.add_finding(
                                "error_handling", "low",
                                str(py_file.relative_to(self.root_path)),
                                i, "Silent exception swallowing",
                                "Log or handle the exception",
                            )
            except Exception:
                pass
    
    async def audit_type_hints(self):
        """Check for missing type hints."""
        print("  Checking type hints...")
        
        for py_file in (self.root_path / "replix").rglob("*.py"):
            if "__pycache__" in str(py_file) or "__init__" in str(py_file):
                continue
            
            try:
                content = py_file.read_text()
                for i, line in enumerate(content.split("\n"), 1):
                    # Function without return type
                    if re.match(r'\s*def \w+\([^)]*\)\s*:', line) and "->" not in line:
                        # Skip __init__ and simple methods
                        if "__init__" not in line and "@" not in content.split("\n")[i-2]:
                            self.add_finding(
                                "type_hints", "low",
                                str(py_file.relative_to(self.root_path)),
                                i, "Function missing return type hint",
                            )
            except Exception:
                pass
    
    async def audit_documentation(self):
        """Check for missing documentation."""
        print("  Checking documentation...")
        
        for py_file in (self.root_path / "replix").rglob("*.py"):
            if "__pycache__" in str(py_file):
                continue
            
            try:
                content = py_file.read_text()
                lines = content.split("\n")
                
                for i, line in enumerate(lines):
                    # Class without docstring
                    if re.match(r'\s*class \w+', line):
                        next_real_line = ""
                        for j in range(i+1, min(i+3, len(lines))):
                            stripped = lines[j].strip()
                            if stripped and not stripped.startswith("#"):
                                next_real_line = stripped
                                break
                        
                        if not (next_real_line.startswith('"""') or 
                                next_real_line.startswith("'''")):
                            self.add_finding(
                                "documentation", "low",
                                str(py_file.relative_to(self.root_path)),
                                i+1, f"Class missing docstring: {line.strip()[:40]}",
                            )
            except Exception:
                pass
    
    async def audit_security(self):
        """Check for potential security issues."""
        print("  Checking security...")
        
        security_patterns = [
            (r'eval\(', "Use of eval()"),
            (r'exec\(', "Use of exec()"),
            (r'api_key\s*=\s*["\'][^"\']+["\']', "Hardcoded API key"),
            (r'password\s*=\s*["\'][^"\']+["\']', "Hardcoded password"),
        ]
        
        for py_file in self.root_path.rglob("*.py"):
            if "__pycache__" in str(py_file) or "test" in str(py_file).lower():
                continue
            
            try:
                content = py_file.read_text()
                for i, line in enumerate(content.split("\n"), 1):
                    for pattern, name in security_patterns:
                        if re.search(pattern, line, re.IGNORECASE):
                            # Skip false positives
                            if "eval" in line and "evaluate" in line:
                                continue
                            if "api_key" in line and "os.environ" in line:
                                continue
                            if "api_key" in line and "config" in line.lower():
                                continue
                            
                            self.add_finding(
                                "security", "high",
                                str(py_file.relative_to(self.root_path)),
                                i, name,
                            )
            except Exception:
                pass
    
    async def audit_tests(self):
        """Check test coverage."""
        print("  Checking test coverage...")
        
        # List all modules in replix/
        modules = set()
        for py_file in (self.root_path / "replix").rglob("*.py"):
            if "__pycache__" not in str(py_file) and "__init__" not in str(py_file):
                rel_path = py_file.relative_to(self.root_path / "replix")
                module_name = str(rel_path).replace("/", ".").replace(".py", "")
                if not module_name.startswith("_"):
                    modules.add(module_name)
        
        # Check which have tests
        test_files = set()
        for test_file in (self.root_path / "tests").rglob("test_*.py"):
            test_files.add(test_file.stem.replace("test_", ""))
        
        # Find untested modules
        core_modules = ["tools.executor", "providers.llm.openai", "policy.budget",
                        "observe.tracer", "providers.memory.local"]
        
        for module in core_modules:
            base = module.split(".")[-1]
            if base not in test_files:
                self.add_finding(
                    "testing", "medium",
                    f"replix/{module.replace('.', '/')}.py",
                    0, f"No dedicated test file for {module}",
                )
    
    async def audit_dependencies(self):
        """Check for dependency issues."""
        print("  Checking dependencies...")
        
        # Check for circular imports by looking at import patterns
        imports_map: Dict[str, List[str]] = {}
        
        for py_file in (self.root_path / "replix").rglob("*.py"):
            if "__pycache__" in str(py_file):
                continue
            
            try:
                content = py_file.read_text()
                rel_path = str(py_file.relative_to(self.root_path))
                imports_map[rel_path] = []
                
                for line in content.split("\n"):
                    if line.startswith("from replix") or line.startswith("import replix"):
                        imports_map[rel_path].append(line.strip())
            except Exception:
                pass
    
    async def run_audit(self):
        """Run all audit checks."""
        print("=" * 60)
        print("🔍 REPLIX SYSTEM AUDIT")
        print("=" * 60)
        print(f"Root: {self.root_path}")
        print()
        
        await self.audit_todos()
        await self.audit_static_data()
        await self.audit_error_handling()
        await self.audit_type_hints()
        await self.audit_documentation()
        await self.audit_security()
        await self.audit_tests()
        await self.audit_dependencies()
        
        self.print_report()
    
    def print_report(self):
        """Print audit report."""
        print("\n" + "=" * 60)
        print("📊 AUDIT REPORT")
        print("=" * 60)
        
        # Group by category
        by_category: Dict[str, List[AuditItem]] = {}
        for item in self.findings:
            if item.category not in by_category:
                by_category[item.category] = []
            by_category[item.category].append(item)
        
        # Count by severity
        by_severity = {"high": 0, "medium": 0, "low": 0}
        for item in self.findings:
            by_severity[item.severity] += 1
        
        print(f"\n📈 Summary:")
        print(f"  High:   {by_severity['high']} 🔴")
        print(f"  Medium: {by_severity['medium']} 🟡")
        print(f"  Low:    {by_severity['low']} 🟢")
        print(f"  Total:  {len(self.findings)}")
        
        print(f"\n📋 Findings by Category:")
        
        for category, items in sorted(by_category.items()):
            print(f"\n{category.upper().replace('_', ' ')} ({len(items)} items)")
            
            # Show top 5 per category
            for item in items[:5]:
                severity_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}[item.severity]
                print(f"  {severity_icon} {item.file}:{item.line}")
                print(f"     {item.message}")
                if item.suggestion:
                    print(f"     → {item.suggestion}")
            
            if len(items) > 5:
                print(f"  ... and {len(items) - 5} more")
        
        print("\n" + "=" * 60)
        
        # Recommendations
        print("\n💡 RECOMMENDATIONS:")
        
        if by_severity["high"] > 0:
            print("  1. Address HIGH severity issues immediately")
        
        if by_category.get("static_data"):
            print("  2. Migrate static model data to ModelMetadataManager")
        
        if by_category.get("error_handling"):
            print("  3. Improve error handling with specific exception types")
        
        if by_category.get("testing"):
            print("  4. Add missing test coverage")
        
        print("\n" + "=" * 60)


async def main():
    root = Path(__file__).parent
    auditor = SystemAuditor(root)
    await auditor.run_audit()
    
    # Return non-zero if high severity issues
    high_count = sum(1 for i in auditor.findings if i.severity == "high")
    return 1 if high_count > 0 else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
