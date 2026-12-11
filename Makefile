# ICT Help Desk Ticket Management — task runner
# Run `make` on its own to see everything you can do.
PY := .venv/bin/python

.PHONY: help setup data prep models analysis thesis chapters dashboard demo demo-lan serve all \
	rating-validate rating-sample rating-kappa rating-build \
        learn-status learn-curve \
        m1 m2 m3 m4 m4a m4-export end2end export export-cascade web clean-cache \
        clean-results status tickets seed usb usb-windows

help:
	@echo ""
	@echo "  SETUP"
	@echo "    make setup        create .venv and install from requirements.txt"
	@echo "    make data         regenerate the synthetic corpus (skip if using real data)"
	@echo ""
	@echo "  PIPELINE            (make all runs everything in order)"
	@echo "    make prep         screening, cleaning, the shared train/test split"
	@echo "    make models       all four models"
	@echo "    make analysis     tables, representation, abstention, archive density, figures"
	@echo "    make chapters     write Chapters Four & Five into docs/"
	@echo "    make dashboard    build results/dashboard.html"
	@echo "    make all          prep -> models -> analysis -> chapters -> dashboard"
	@echo ""
	@echo "  ONE MODEL AT A TIME"
	@echo "    make end2end      Arm A  the end-to-end model"
	@echo "    make m1           Arm B  B1 classification (run before m2/m3)"
	@echo "    make m2           Arm B  B2 routing       (needs m1)"
	@echo "    make m3           Arm B  B3 recommendation (needs m1)"
	@echo "    make m4           Arm B  B4 auto-resolution gate (needs m1-m3)"
	@echo "    make m4a          Arm A  the same gate on Arm A's signals (needs end2end)"
	@echo ""
	@echo "  DEMO"
	@echo "    make export       persist all four models, and build the front end"
	@echo "    make web          build the front end only (landing, submit, track)"
	@echo "    make demo         serve on this machine only"
	@echo "    make serve        the same, without re-exporting first"
	@echo "    make demo-lan     serve on the local network too (projector, phone)"
	@echo "                        /                the landing page"
	@echo "                        /submit /track   open and follow a ticket"
	@echo "                        /end-to-end      Arm A  end-to-end"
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

# B4 reads the DEPLOYED B2 and B3, so it scores tickets with the same models
# the prototype serves rather than with a second refit that could differ.
# That makes the three cascade bundles a prerequisite of m4, and m4 a
# prerequisite of its own export -- which is why these are ordered
# explicitly here instead of being folded into one target.
m4:        ; $(PY) -m models.autoresolve.run
m4-export: ; $(PY) -m models.autoresolve.export

# The control for m4. Arm B's gate is built from B1, B2 and B3's outputs, so
# "Arm B can automate and Arm A cannot" is true by construction rather than by
# measurement. m4a puts the same gate, the same target and the same risk
# procedure on Arm A's own signals, so the chapter can say what the cascade is
# actually worth. Needs end2end for the branch cache; compares against m4 when
# t423 is present. First run fits fifty cross-validated branches (~1h), then
# caches to results/cache/oof_arm_a_*.npz.
m4a:       ; $(PY) -m models.autoresolve.run_a

# The relevance-rating instrument (Sec. 3.8.1). Not part of `analysis`: it
# needs ICT staff, not compute. `rating-validate` is the one step that runs
# unattended -- it proves the method recovers a partition that is already
# known, before any staff time is requested.
rating-validate: ; $(PY) -m tools.relevance_rating validate
rating-sample:   ; $(PY) -m tools.relevance_rating sample
rating-kappa:    ; $(PY) -m tools.relevance_rating agreement
rating-build:    ; $(PY) -m tools.relevance_rating build

models:    end2end m1 m2 m3 export-cascade m4

analysis:
	$(PY) -m analysis.assemble_tables
	$(PY) -m analysis.representation
	$(PY) -m analysis.abstention
	$(PY) -m analysis.learn --curve
	$(PY) -m analysis.resolution_ranking
	$(PY) -m analysis.archive_density
	$(PY) -m analysis.split_protocol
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

# write_chapters reads the document update_thesis writes, so the two must
# run in that order. `make thesis` does both; `make chapters` refreshes the
# results prose alone, against the structural revision already on disk.
thesis:    ; $(PY) -m analysis.update_thesis && $(PY) -m analysis.write_chapters
chapters:  ; $(PY) -m analysis.write_chapters
dashboard: ; $(PY) -m analysis.build_dashboard

# The three bundles B4 needs before it can be evaluated at all.
export-cascade:
	$(PY) -m models.classification.export
	$(PY) -m models.routing.export
	$(PY) -m models.recommendation.export

# The landing page, the ticket form and the tracking page are a React build
# that the Python server serves at "/". Needs node; if it is absent the server
# still runs and says so on the front page, and every other view works.
web:
	@cd web && [ -d node_modules ] || npm install
	@cd web && npm run build

export: export-cascade web
	$(PY) -m models.end_to_end.export
	$(PY) -m models.autoresolve.export

demo-lan: export
	@echo ""
	@echo "  serving on the local network, behind a generated password"
	@echo "  (printed below; this machine itself is exempt)"
	@echo ""
	$(PY) -m models.end_to_end.serve --lan --auth

demo: export
	@echo ""
	@echo "  ONE address for everything:  http://127.0.0.1:8000/"
	@echo ""
	@echo "  /                 the front door -- what the system does"
	@echo "  /submit  /track   open a ticket, then follow it"
	@echo "  /portal           the full support centre"
	@echo "  /helpdesk         staff queue        /console  one ticket, all four models"
	@echo "  /end-to-end       Arm A              /cascade  Arm B chained"
	@echo "  /classification /routing /recommendation       B1 B2 B3 alone"
	@echo "  /dashboard        Chapter Four evidence"
	@echo ""
	$(PY) -m models.end_to_end.serve

# The same server, taking the bundles already on disk. `make demo` re-exports
# first, which is right before a demonstration and wrong when the bundles have
# not changed and the page is simply wanted again. Leave the terminal open:
# the server stops when it closes, and the first ticket after a start waits
# about a minute for the encoder, then every one after is about a second.
serve:
	@echo ""
	@echo "  open      http://127.0.0.1:8000/             (everything is linked from here)"
	@echo "  helpdesk  http://127.0.0.1:8000/helpdesk     (staff)"
	@echo "  portal    http://127.0.0.1:8000/portal       (requesters)"
	@echo "  console   http://127.0.0.1:8000/console      (one ticket, all four models)"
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
	@printf "  %-34s %s\n" "B4 auto-resolution gate" "$$([ -f results/artifacts/autoresolve.npz ] && echo ok || echo 'MISSING - make export-cascade && make m4')"
	@printf "  %-34s %s\n" "Arm A auto-resolution gate" "$$([ -f results/artifacts/autoresolve_arm_a.npz ] && echo ok || echo 'MISSING - make m4a')"
	@printf "  %-34s %s\n" "comparison"       "$$([ -f results/tables/t47_head_to_head.csv ] && echo ok || echo 'MISSING - make analysis')"
	@printf "  %-34s %s\n" "dashboard"        "$$([ -f results/dashboard.html ] && echo ok || echo 'MISSING - make dashboard')"
	@printf "  %-34s %s\n" "serving bundles"  "$$([ -f results/deploy/end_to_end.joblib ] && [ -f results/deploy/classification.joblib ] && [ -f results/deploy/routing.joblib ] && [ -f results/deploy/recommendation.joblib ] && [ -f results/deploy/autoresolve.joblib ] && echo 'ok (all five)' || echo 'MISSING - make export')"
	@printf "  %-34s %s\n" "navigation"       "$$($(PY) -m tools.check_nav >/dev/null 2>&1 && echo ok || echo 'DRIFTED - python -m tools.check_nav')"
	@echo ""

clean-cache:
	rm -rf results/cache results/deploy
	@echo "  caches dropped - the next run refits from scratch (slow)"

clean-results:
	rm -rf results/tables results/figures results/artifacts results/predictions
	@echo "  results dropped - run 'make all'"
