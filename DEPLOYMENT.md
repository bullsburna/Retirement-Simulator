# Running Retirement lab

## Local server

Use Python 3.12 and a virtual environment. Install the runtime with `python -m pip install -r requirements-app.txt`. Use `requirements.txt` instead for the optional market refresh tools. Direct runtime versions are pinned. Transitive packages and the Docker base image can change.

Run `python -m streamlit run app.py --server.address=127.0.0.1` from the repository root. Open [the local dashboard](http://localhost:8501) and stop it with Ctrl+C. SQLite builds in the writable data directory. The bundled inputs need no account or credentials.

## Container

Run these commands from the repository root on a Docker host.

```sh
docker build -t retirement-lab:review .
docker run --rm --name retirement-lab -d -p 127.0.0.1:8501:8501 retirement-lab:review
curl --fail --retry 15 --retry-all-errors --retry-delay 2 --max-time 5 http://127.0.0.1:8501/_stcore/health
docker logs retirement-lab
```

Open the local dashboard and verify the three summary cards. Switch to long-run proxies, open Backtest and run the five-year test. With default weights and seed, the bundled data should give 53 windows. Stop the container with `docker stop retirement-lab`.

The image runs as a non-root user. It includes both source snapshots and rebuilds SQLite at startup on the first session. No persistent volume is necessary. Refresh the snapshots outside the container and rebuild for a new release. The deployment does not need FRED credentials.

## Release and rollback

The test workflow builds a disposable container, renders the app through Streamlit's test harness and checks the local HTTP health endpoint. It does not publish images or deploy to an external service.

For a private deployment, use the same image on a host that supports port 8501 and WebSockets. Keep the service private until access controls, HTTPS, data redistribution permissions and resource limits have been reviewed. Budget for concurrent sessions and measure memory on the target host. Each session keeps results in memory. A restart clears user inputs. For rollback, retain the previous image tagged with its commit SHA and switch the host back to that image.

## Performance check

Run `python benchmark.py`. It compares 50,000 paths over 35 saving and 30 spending years and checks every displayed percentile and funding rate for equality. On the development machine, peak traced allocations were 53.4 MiB with both path matrices versus 3.0 MiB without them. This measures the engine through tracemalloc and excludes process overhead, the dashboard and database loading. Times and memory vary by environment.

For Advanced mode, include the advanced package and data/fund_history.csv. Run the default comparison and check all three exports. Only optional symbol lookup requires outbound Yahoo Finance access. Review provider terms and data permissions before public use.
