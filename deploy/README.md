# Run the public site

This is how the live app is served: one container on a small server, behind a web server that handles
HTTPS. It uses about 100 MB of memory.

You need a Linux server with Docker, a name that points to it, and an API that speaks the OpenAI
format for the shared models.

## 1. Settings on the server

Put them in `/opt/blog-agent/env`, readable by root only. The key never leaves the server.

```
BLOG_AGENT_GATEWAY_URL=https://api.example.com/v1
BLOG_AGENT_GATEWAY_KEY=...
BLOG_AGENT_GATEWAY_MODELS=best-model,second-choice,third-choice
BLOG_AGENT_MAX_PARALLEL=2
```

## 2. The app

From your own computer:

```bash
SERVER=user@host SITE=blog.example.com ./deploy/deploy.sh
```

It builds the image, sends it over SSH and starts it on `127.0.0.1:8200`. If the new version does not
answer within 40 seconds, the one before it is started again. Posts are in the volume `blog-agent-data`.

`SSH_OPTIONS` adds options for `ssh`. `LINK` names a container on the server that the app should reach as
`http://gateway`, for when the models are served there.

## 3. HTTPS

For [Caddy](https://caddyserver.com), which gets the certificate by itself:

```
blog.example.com {
	@whole not path /api/runs/*/events
	encode @whole zstd gzip
	request_body {
		max_size 256KB
	}
	reverse_proxy 127.0.0.1:8200
}
```

Live updates are left out of the compression so that they arrive at once. The limits count addresses, so
the web server in front must set `X-Forwarded-For` itself and not pass on what a visitor sent. Caddy does.

## Looking after it

| To | Run on the server |
|:--|:--|
| See problems | `sudo docker logs --tail 50 blog-agent` |
| Check that it answers | `curl http://127.0.0.1:8200/api/health` |
| Change a limit | Edit `/opt/blog-agent/env`, then deploy again |
| Take it down | `sudo docker stop blog-agent` |

The logs hold run ids and errors. They hold no topics, keys or addresses.
