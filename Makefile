# Shortcuts for the two GPU machines, read only:
#   make gpu                              status of the GPU host (scripts/status.sh --remote)
#   make lap [T=<x.trycloudflare.com>]    status of the personal laptop through its Cloudflare tunnel; T saves a new
#                                         address (cloudflared prints one at every start), later calls reuse it
TUNNEL_FILE := $(HOME)/.config/nhabe/laptop_tunnel

.PHONY: help gpu lap

help:
	@sed -n "2,4s/^# //p" Makefile

gpu:
	@bash scripts/status.sh --remote

lap:
ifneq ($(T),)
	@mkdir -p $(dir $(TUNNEL_FILE)) && echo '$(T)' | sed 's#^https://##; s#/$$##' > $(TUNNEL_FILE)
endif
	@test -s $(TUNNEL_FILE) || { echo 'no tunnel address yet: make lap T=<x.trycloudflare.com>' >&2; exit 2; }
	@bash scripts/status.sh --laptop "$$(cat $(TUNNEL_FILE))"
