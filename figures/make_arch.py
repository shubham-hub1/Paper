"""Same combined diagram as make_arch_paper.py, saved as architecture.svg."""
import runpy, sys
sys.argv = ["make_arch_paper.py", "architecture.svg"]
runpy.run_path("make_arch_paper.py")
