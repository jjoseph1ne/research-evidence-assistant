# Deployment

## GitHub Pages

After release approval, choose **Settings → Pages → Deploy from a branch**, then select the release branch and `/docs`. All replay assets use relative URLs for project sites hosted under a repository subpath. See [GitHub Pages publishing sources](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

## Render readiness

| Setting | Proposed value |
| --- | --- |
| Service | Python Web Service |
| Build command | `python -m compileall -q serve_replay.py` |
| Start command | `python serve_replay.py --host 0.0.0.0` |
| Port | Render's `PORT` environment variable |
| Health check | `/healthz` |
| Dependencies | Python 3.12+ standard library |
| Credentials and storage | None for the replay |

The public process serves four explicit assets and a health route. It exposes no model, upload, save, or study-data endpoints. Review controls are tab-local. The Python preview server is standard-library development infrastructure. For sustained public Python hosting, use a production-serving layer with request limits, or publish the static assets directly on Pages.

The original local backend binds to loopback and includes mutable research and live-provider endpoints. Public live deployment would need authentication, per-user storage isolation, rate and spend enforcement, input and egress controls, and a production server. Cloud deployment remains pending. See [Render web services](https://render.com/docs/web-services) and [health checks](https://render.com/docs/health-checks).
