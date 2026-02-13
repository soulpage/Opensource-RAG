import torch
import sys
from streamlit.web import cli

print(f"Preloaded Torch: {torch.__version__}")

if __name__ == "__main__":
    # Set arguments for streamlit
    sys.argv = ["streamlit", "run", "app.py"]
    sys.exit(cli.main())
