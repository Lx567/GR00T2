# Contributing to GR00T 2 Open-Source Project

We warmly welcome contributions, issues, feedback, and discussions from the robotics, embodied AI, and machine learning communities!

---

## 1. How to Contribute / 贡献流程

1. **Fork the Repository**:
   Click the **Fork** button on top right of the GitHub page to create your own copy.

2. **Clone your Fork**:
   ```bash
   git clone https://github.com/<your-username>/GR00T2.git
   cd GR00T2
   ```

3. **Create a Feature Branch**:
   ```bash
   git checkout -b feature/your-feature-name
   # or
   git checkout -b fix/your-bugfix-name
   ```

4. **Install Dependencies & Editable Package**:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

5. **Make your changes & Add Tests**:
   - Follow PEP 8 and standard PyTorch clean code conventions.
   - Maintain type annotations and docstrings.
   - If introducing new mathematical modules or robotic interfaces, provide corresponding unit tests under `tests/`.

6. **Run Full Verification Suite**:
   ```bash
   pytest tests -v
   groot2-verify-all
   ```
   Ensure all 30 unit tests pass with 0 failures before submitting.

7. **Commit & Push**:
   ```bash
   git add .
   git commit -m "feat(module): describe your feature clearly"
   git push origin feature/your-feature-name
   ```

8. **Submit a Pull Request (PR)**:
   Open a PR to `main` branch with a clear description of the motivation, changes, and verification logs.

---

## 2. Code Style & Standards

- **Formatting**: `black`, `isort`, `flake8`.
- **Type Checking**: Full typing annotations (`mypy` compatible).
- **Architecture Integrity**: Keep modules cleanly separated (`models`, `rl`, `x_adapt`, `agentic`, `humanoid`, `deployment`, `data`).

Thank you for helping push open robotics forward! 🤖🚀
