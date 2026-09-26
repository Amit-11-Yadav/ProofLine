# Deploy to Render

The Render Blueprint runs the React frontend and Caddy in a public web service
and FastAPI in a private service. Caddy serves the UI and proxies `/api/*` to
FastAPI with the API key added server-side. The browser never receives that
key, and the app uses one origin, so no public CORS configuration is needed.

## Deploy

1. Push the repository to a Git provider supported by Render.
2. In the Render Dashboard, choose **New > Blueprint** and select this
   repository. Render reads `render.yaml` and creates both services.
3. Enter `SERPER_API_KEY` when prompted. Enter `ELEVENLABS_API_KEY` to enable
   speech input and spoken results; it can be left blank if voice features are
   not needed.
4. Wait for both services to finish deploying, then open the public
   `proofline-web` URL.

The Blueprint generates `FACTCHECK_API_KEY` in a shared Render environment
group used by both services. It also gives Caddy the API's private hostname.
Do not put the key in frontend code or a `VITE_` variable. Render environment
variables replace the local root `.env` file for deployment.

## Update the deployment

After the Blueprint is linked, push a commit to its connected branch to trigger
Render's automatic deployment. Render rebuilds the Docker images from the
repository and restarts the services. The Hugging Face cache remains on the
persistent disk, so model weights do not need to be downloaded again after a
normal code deployment. Update secrets in the Render Dashboard, not in the
repository, then redeploy the API service if a secret changes.

Render performs the Docker builds remotely. Docker Desktop and Node.js are not
required on the development machine to deploy. Install Docker Desktop with
WSL 2 on Windows only if you also want to build and test containers locally.

## Resources and models

The API uses the published Hugging Face classifier and retriever because
`data/` and `models/` are excluded from the Docker build context. Model weights
download on first use and are cached on the attached 10 GB persistent disk.
The API is configured with a 2 CPU / 8 GB RAM plan because both transformer
models run on CPU on Render. The Caddy service uses a 0.5 CPU / 512 MB plan.
These are paid Render resources; check current Render pricing before creating
the Blueprint. Reducing API memory may cause model loading or inference to run
out of memory.

Ollama is not part of the Render deployment. It is only used for optional CLI
justifications and is not involved in normal claim verification.

## Check the deployment

- Open the public service URL and confirm the UI loads.
- Submit a claim and confirm the result includes evidence and sources.
- Test microphone input and spoken output if `ELEVENLABS_API_KEY` is set.
- Check the API service logs if model download, search, or speech requests
  fail. The first claim may take longer while the model files are downloaded.