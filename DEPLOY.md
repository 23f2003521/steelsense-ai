# Deploy guide

The ONNX models (~128 MB) are not stored in git. They are published as **GitHub Release assets**, and the
app downloads them on first start using `STEELSENSE_MODEL_URL`.

## 1. Push the code to GitHub

```bash
# create an empty repo named steelsense-ai on github.com first (no README)
cd steelsense-ai
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/steelsense-ai.git
git branch -M main
git push -u origin main
```

## 2. Publish the models as a release

On GitHub: **Releases → Draft a new release → tag `v1.0.0`**. Attach `unet_b3.onnx` and `unet_b4.onnx`,
then publish. The model URL is:

```
https://github.com/YOUR_GITHUB_USERNAME/steelsense-ai/releases/download/v1.0.0
```

(With the GitHub CLI: `gh release create v1.0.0 models/unet_b3.onnx models/unet_b4.onnx -t "Models v1.0.0"`)

## 3. Deploy on Hugging Face Spaces (free)

1. https://huggingface.co/new-space, name it `steelsense-ai`, choose **Docker → Blank**, hardware **CPU basic (free)**.
2. In the Space: **Settings → Variables and secrets**:
   - Variable `STEELSENSE_MODEL_URL` = the release URL from step 2
   - (optional) Secret `GROQ_API_KEY` or `GEMINI_API_KEY` for AI-written QC reports
3. Push the same code to the Space:

```bash
git remote add space https://huggingface.co/spaces/YOUR_HF_USERNAME/steelsense-ai
git push space main
# username = HF username, password = an HF access token with "write" permission
```

The build takes about 3-5 minutes. The app is then live at
`https://huggingface.co/spaces/YOUR_HF_USERNAME/steelsense-ai`, with the API docs at `.../docs` on the
`*.hf.space` URL.

## 4. Finish the README

Replace `YOUR_GITHUB_USERNAME`, `YOUR_HF_USERNAME` and `YOUR_LINKEDIN` in `README.md`, then commit and push to both remotes.
