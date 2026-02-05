# Contributing to Medical Image Analysis

Thank you for your interest in contributing to this project.

## How to Contribute

### Reporting Issues

1. Check existing issues to avoid duplicates
2. Use the issue template when available
3. Provide clear reproduction steps
4. Include system information (Python version, OS, GPU)

### Submitting Changes

1. Fork the repository
2. Create a feature branch from `main`
3. Make your changes
4. Run tests to ensure nothing is broken
5. Submit a pull request

### Development Setup

```bash
# Clone your fork
git clone https://github.com/yourusername/medical-image-analysis.git
cd medical-image-analysis

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install pytest black flake8
```

### Code Style

- Follow PEP 8 guidelines
- Use type hints for function parameters
- Include docstrings for all public functions and classes
- Maximum line length: 100 characters

### Running Tests

```bash
pytest tests/
```

### Pull Request Guidelines

- Keep changes focused and atomic
- Update documentation if needed
- Add tests for new functionality
- Ensure all tests pass
- Write clear commit messages

## Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help maintain a welcoming environment

## Questions

For questions about the project, open a discussion or issue on GitHub.
