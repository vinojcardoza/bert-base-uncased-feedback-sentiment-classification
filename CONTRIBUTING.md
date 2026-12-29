# Contributing

Thanks for your interest in improving this project. Bug reports, fixes, documentation updates and ideas are all welcome.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting bugs and suggesting features

Open an issue using one of the templates. For bugs, include:

- What you ran and what happened (the full error message or output)
- Your OS, Python version, device (CPU, CUDA or MPS) and the output of `pip freeze | grep -E "torch|transformers|datasets|tokenizers|accelerate"`

To report a security problem, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.

## Making changes

1. Fork the repository and create a branch from `master`.
2. Set up the environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Make your change. Keep the style of `main.py`: short functions, comments that explain why, and docstrings on functions.
4. Check that `python main.py` still runs from start to finish. If your change affects the model's accuracy or F1, include the before and after `test_accuracy` and `test_f1` in your pull request.
5. Update `README.md` if you change behaviour, hyperparameters, outputs or requirements.
6. Open a pull request and fill in the template.

## Model and dataset

The published model lives on the Hugging Face Hub at [`vinojcardoza/bert-base-uncased-feedback-sentiment-classification`](https://huggingface.co/vinojcardoza/bert-base-uncased-feedback-sentiment-classification), and the dataset at [`vinojcardoza/feedback-sentiment-classification`](https://huggingface.co/datasets/vinojcardoza/feedback-sentiment-classification). Problems with the dataset's labels or text can be reported as issues here too.

## License

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
