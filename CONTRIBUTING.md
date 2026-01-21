# Contributing to MAIN

This project welcomes contributions and suggestions. Most contributions require you to
agree to a Contributor License Agreement (CLA) declaring that you have the right to,
and actually do, grant us the rights to use your contribution. For details, visit
https://cla.microsoft.com.

When you submit a pull request, a CLA-bot will automatically determine whether you need
to provide a CLA and decorate the PR appropriately (e.g., label, comment). Simply follow the
instructions provided by the bot. You will only need to do this once across all repositories using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## How to Contribute

### Reporting Issues

If you find a bug or have a feature request, please open an issue on GitHub. When reporting bugs, please include:

- A clear and descriptive title
- Steps to reproduce the issue
- Expected behavior vs actual behavior
- Your environment (OS, Python version, GPU type, etc.)
- Any relevant logs or error messages

### Submitting Pull Requests

1. Fork the repository and create your branch from `main`.
2. If you've added code that should be tested, add tests.
3. Ensure your code follows the existing code style.
4. Make sure your code lints (we use pre-commit hooks with isort and black).
5. Write a clear commit message describing your changes.
6. Open a pull request with a clear title and description.

### Development Setup

```bash
# Clone your fork
git clone https://github.com/microsoft/MAIN.git
cd MAIN

# Install dependencies
pip install -r requirements.txt

# Install pre-commit hooks
pip install pre-commit
pre-commit install
```

### Code Style

This project uses:
- **black** for code formatting
- **isort** for import sorting

Please run `pre-commit run --all-files` before submitting your pull request.

### Build Instructions

To run the full MAIN pipeline:

```bash
# 1. Prepare seed data
bash data/seed/download.sh
python data/seed/convert.py

# 2. Run mutual alignment training
sh -x run_MAIN.sh

# 3. Process unlabeled data
python data/unlabelled/falcon_refinedweb.py

# 4. Run mutual filtering
sh -x scripts/mutual_filter.sh

# 5. Train final model
sh -x scripts/train_final.sh
```

## Questions?

Feel free to open an issue or contact the maintainers if you have any questions about contributing.
