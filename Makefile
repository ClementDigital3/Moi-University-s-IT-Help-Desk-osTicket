# ICT Help Desk Ticket Management — task runner
# Run `make` on its own to see everything you can do.
PY := .venv/bin/python

.PHONY: help setup data prep models analysis chapters dashboard demo demo-lan all \
        learn-status learn-curve \
        m1 m2 m3 end2end export clean-cache clean-results status tickets seed usb usb-windows

help:
	@echo ""
	@echo "  SETUP"
	@echo "    make setup        create .venv and install from requirements.txt"
	@echo "    make data         regenerate the synthetic corpus (skip if using real data)"
	@echo ""
	@echo "  PIPELINE            (make all runs everything in order)"
	@echo "    make prep         screening, cleaning, the shared train/test split"
	@echo "    make models       all four models"
	@echo "    make analysis     assemble tables, representation test, comparison, figures"
	@echo "    make chapters     write Chapters Four & Five into docs/"
	@echo "    make dashboard    build results/dashboard.html"
	@echo "    make all          prep -> models -> analysis -> chapters -> dashboard"
	@echo ""
	@echo "  ONE MODEL AT A TIME"
	@echo "    make end2end      Arm A  the end-to-end model"
	@echo "    make m1           Arm B  B1 classification (run before m2/m3)"
	@echo "    make m2           Arm B  B2 routing       (needs m1)"
	@echo "    make m3           Arm B  B3 recommendation (needs m1)"
	@echo ""
	@echo "  DEMO"
	@echo "    make export       persist all four models for serving"
	@echo "    make demo         serve on this machine only"
	@echo "    make demo-lan     serve on the local network too (projector, phone)"
	@echo "                        /                Arm A  end-to-end"
	@echo "                        /classification  Arm B  B1 alone"
	@echo "                        /routing         Arm B B2 alone"
	@echo "                        /recommendation  Arm B B3 alone"
	@echo "                        /cascade         all three chained"
	@echo "                        /dashboard       Chapter Four evidence"
	@echo ""
	@echo "  LEARNING FROM USE"
	@echo "    make learn-status move recorded decisions into the training store"
	@echo "    make learn-curve  measure what corpus size buys (Table 4.18)"
	@echo ""
	@echo "  TICKETS"
	@echo "    make tickets      where tickets went, and every hand-off"
	@echo "    make seed         put demonstration tickets in the queue"
	@echo ""
	@echo "  PRESENTING"
	@echo "    make usb DRIVE=/media/you/STICK   build the offline drive"
	@echo "    make usb-windows                  add a Windows runtime (once)"
	@echo ""
	@echo "  HOUSEKEEPING"
	@echo "    make status       what has been run, what is stale"
	@echo "    make clean-cache  drop cached embeddings and fitted models (forces a refit)"
	@echo ""

setup:
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

data:      ; $(PY) tools/generate_dataset.py
prep:      ; $(PY) -m analysis.preprocess
end2end:   ; $(PY) -m models.end_to_end.run
m1:        ; $(PY) -m models.classification.run
m2:        ; $(PY) -m models.routing.run
m3:        ; $(PY) -m models.recommendation.run
models:    end2end m1 m2 m3

analysis:
	$(PY) -m analysis.assemble_tables
	$(PY) -m analysis.representation
	$(PY) -m analysis.abstention
	$(PY) -m analysis.learn --curve
	$(PY) -m analysis.resolution_ranking
	$(PY) -m analysis.compare
	$(PY) -m analysis.figures

tickets:
	$(PY) -m tools.tickets

seed:
	$(PY) -m tools.seed_demo

# Build the Windows runtime once (needs internet), then: make usb DRIVE=...
usb-windows:
	@bash tools/build_windows_runtime.sh

# make usb DRIVE=/media/you/STICK
usb:
	@[ -n "$(DRIVE)" ] || { echo "  usage: make usb DRIVE=/media/you/STICK"; exit 1; }
	@bash tools/make_usb.sh "$(DRIVE)"

learn-status: ; $(PY) -m analysis.learn --promote
learn-curve:  ; $(PY) -m analysis.learn --curve

chapters:  ; $(PY) -m analysis.write_chapters
dashboard: ; $(PY) -m analysis.build_dashboard

export:
	$(PY) -m models.end_to_end.export
	$(PY) -m models.classification.export
	$(PY) -m models.routing.export
	$(PY) -m models.recommendation.export

demo-lan: export
	@echo ""
	@echo "  serving on the local network, behind a generated password"
	@echo "  (printed below; this machine itself is exempt)"
	@echo ""
	$(PY) -m models.end_to_end.serve --lan --auth

demo: export
	@echo ""
	@echo "  /  /classification  /routing  /recommendation  /cascade  /dashboard"
	@echo ""
	$(PY) -m models.end_to_end.serve

all: prep models analysis chapters dashboard
	@echo ""
	@echo "  done. dashboard: results/dashboard.html"
	@echo "        chapters : docs/"

status:
	@echo ""
	@printf "  %-34s %s\n" "corpus"           "$$([ -f data/processed/split_train.csv ] && echo ok || echo 'MISSING - make prep')"
	@printf "  %-34s %s\n" "end-to-end model" "$$([ -f results/tables/t43_armA_classification_routing.csv ] && echo ok || echo 'MISSING - make end2end')"
	@printf "  %-34s %s\n" "B1 classification" "$$([ -f results/artifacts/classification.npz ] && echo ok || echo 'MISSING - make m1')"
	@printf "  %-34s %s\n" "B2 routing"  "$$([ -f results/artifacts/routing.npz ] && echo ok || echo 'MISSING - make m2')"
	@printf "  %-34s %s\n" "B3 recommendation" "$$([ -f results/artifacts/recommendation.npz ] && echo ok || echo 'MISSING - make m3')"
	@printf "  %-34s %s\n" "comparison"       "$$([ -f results/tables/t47_head_to_head.csv ] && echo ok || echo 'MISSING - make analysis')"
	@printf "  %-34s %s\n" "dashboard"        "$$([ -f results/dashboard.html ] && echo ok || echo 'MISSING - make dashboard')"
	@printf "  %-34s %s\n" "serving bundles"  "$$([ -f results/deploy/end_to_end.joblib ] && [ -f results/deploy/classification.joblib ] && [ -f results/deploy/routing.joblib ] && [ -f results/deploy/recommendation.joblib ] && echo 'ok (all four)' || echo 'MISSING - make export')"
	@printf "  %-34s %s\n" "navigation"       "$$($(PY) -m tools.check_nav >/dev/null 2>&1 && echo ok || echo 'DRIFTED - python -m tools.check_nav')"
	@echo ""

clean-cache:
	rm -rf results/cache results/deploy
	@echo "  caches dropped - the next run refits from scratch (slow)"

clean-results:
	rm -rf results/tables results/figures results/artifacts results/predictions
	@echo "  results dropped - run 'make all'"
