(() => {
    "use strict";

    const $ = (id) => document.getElementById(id);
    const chipList = $("chip-list");
    const hashtagInput = $("hashtag-input");
    const runBtn = $("run-btn");
    const claimsList = $("claims-list");
    const groupsList = $("groups-list");
    const boardEmpty = $("board-empty");
    const svg = d3.select("#network-svg");
    const statVideos = $("stat-videos");
    const statAccounts = $("stat-accounts");
    const groupSel = $("group");
    const countInput = $("count-input");
    const networkTypeInputs = [...document.querySelectorAll('input[name="network-type"]')];
    // The backend picker was removed from the form: both offered models are
    // GPU-only, so there is nothing left to choose. Kept as a constant so the
    // request shape does not change.
    const BACKEND = "gpu";
    const modeInputs = [...document.querySelectorAll('input[name="analysis-mode"]')];
    const claimsOverview = $("claims-overview");
    const claimsOverviewList = $("claims-overview-list");
    const claimsOverviewMeta = $("claims-overview-meta");
    const boardPanel = $("board-panel");
    const advancedBtn = $("advanced-btn");
    const advancedPopover = $("advanced-popover");
    const advancedClose = $("advanced-close");
    const claimModel = $("claim-model");
    const claimPrompt = $("claim-prompt");
    const claimMerge = $("claim-merge");
    const promptWarn = $("prompt-warn");

    // Prompts whose output volume makes merging impractical. proposition
    // extracts 2.8x the claims of structured (1299 vs 466 over 94
    // transcripts), and merge candidate pairs grow with the square of that:
    // a run that costs 13,666 pairs under structured costs ~106,000 here,
    // roughly 10 h of judging against a 6 h job limit.
    const SLOW_MERGE_PROMPTS = {
        proposition: "extracts ~2.8x more claims than structured, and merge cost grows "
            + "with the square of that — expect ~8x longer merging, which can exceed "
            + "the 6 h job limit on a large scrape. Consider turning merging off.",
    };

    function updatePromptWarning() {
        if (!promptWarn || !claimPrompt) return;
        const msg = SLOW_MERGE_PROMPTS[claimPrompt.value];
        promptWarn.hidden = !msg;
        promptWarn.textContent = msg || "";
    }
    const accountsFilter = $("accounts-filter");
    const accountsFilterList = $("accounts-filter-list");
    const accountsFilterMeta = $("accounts-filter-meta");
    const accountsAllBtn = $("accounts-all");
    const accountsNoneBtn = $("accounts-none");
    const accountsRemergeBtn = $("accounts-remerge");
    let lastAnalysisJobId = null;
    let lastClaimsData = null;
    let lastFilteredClaims = [];
    const TOP_IN_PAGE = 3;
    const showAllBtn = $("show-all-claims");
    const claimsModal = $("claims-modal");
    const claimsModalList = $("claims-modal-list");
    const claimsModalMeta = $("claims-modal-meta");
    const claimsModalClose = $("claims-modal-close");
    const claimsModalBackdrop = $("claims-modal-backdrop");
    const progressPanel = $("progress-panel");
    const progressState = $("progress-state");
    const progressSteps = $("progress-steps");
    const progressWarn = $("progress-warn");
    const retryPacedBtn = $("retry-paced");
    let lastDownloadJobId = null;

    let hashtags = [];
    let lastResult = null;
    let activeSimulation = null;

    const DEFAULT_COUNT = 200;
    const MIN_COUNT = 1;
    const MAX_COUNT = 1000;
    const POLL_INTERVAL_MS = 1500;
    // The UI only gives up as a backstop: the server reports FAILED/TIMEOUT
    // itself. Each SLURM job may run 6 h (--time=0-6) and a pipeline chains
    // two, so a 200-video claims run (often 30-60 min) must never hit this.
    const POLL_TIMEOUT_MS = 12 * 60 * 60 * 1000;
    // The overview lists the merged claim groups ranked by how many distinct
    // accounts assert them. 100 is well past the point where frequency stops
    // being a signal (most groups sit at 1 account), but the list scrolls and
    // the tail is still worth having for reading rather than ranking.
    const TOP_CLAIMS = 100;

    const currentMode = () => (modeInputs.find(r => r.checked) || {value: "coordination"}).value;

    function escapeHTML(value) {
        const div = document.createElement("div");
        div.textContent = String(value ?? "");
        return div.innerHTML;
    }

    function setMessage(list, message) {
        list.replaceChildren();
        const li = document.createElement("li");
        li.className = "claims-list__placeholder";
        li.textContent = message;
        list.appendChild(li);
    }

    function renderChips() {
        chipList.replaceChildren();
        hashtags.forEach((tag, index) => {
            const chip = document.createElement("span");
            chip.className = "chip";
            chip.append(document.createTextNode(tag + " "));
            const remove = document.createElement("button");
            remove.type = "button";
            remove.setAttribute("aria-label", `Remove ${tag}`);
            remove.textContent = "×";
            remove.addEventListener("click", () => {
                hashtags.splice(index, 1);
                renderChips();
            });
            chip.appendChild(remove);
            chipList.appendChild(chip);
        });
    }

    function addHashtag(raw) {
        let tag = String(raw ?? "").trim().replace(/^#+/, "");
        if (!tag) return;
        tag = "#" + tag;
        if (!hashtags.some(h => h.toLowerCase() === tag.toLowerCase())) {
            hashtags.push(tag);
            renderChips();
        }
    }

    hashtagInput.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === ",") {
            event.preventDefault();
            addHashtag(hashtagInput.value);
            hashtagInput.value = "";
        } else if (event.key === "Backspace" && !hashtagInput.value && hashtags.length) {
            hashtags.pop();
            renderChips();
        }
    });

    document.querySelectorAll(".chip-suggestion").forEach(button => {
        button.addEventListener("click", () => {
            addHashtag(button.dataset.tag);
            hashtagInput.focus();
        });
    });

    function toggleAdvanced(open) {
        if (!advancedPopover) return;
        advancedPopover.hidden = !open;
        if (open) claimModel && claimModel.focus();
    }
    advancedBtn && advancedBtn.addEventListener("click",
        () => toggleAdvanced(advancedPopover.hidden));
    advancedClose && advancedClose.addEventListener("click", () => {
        toggleAdvanced(false);
        advancedBtn && advancedBtn.focus();
    });
    // Escape closes the popover, as a dialog should
    document.addEventListener("keydown", e => {
        if (e.key === "Escape" && claimsModal && !claimsModal.hidden) {
            closeClaimsModal();
            return;
        }
        if (e.key === "Escape" && advancedPopover && !advancedPopover.hidden) {
            toggleAdvanced(false);
            advancedBtn && advancedBtn.focus();
        }
    });
    // the settings only apply to claims mode, so hide the entry point elsewhere
    function syncAdvancedVisibility(mode) {
        if (!advancedBtn) return;
        const claims = mode === "claims";
        advancedBtn.hidden = !claims;
        if (!claims) toggleAdvanced(false);
    }

    modeInputs.forEach(r => r.addEventListener("change", () => {
        showMode(currentMode());
        syncAdvancedVisibility(currentMode());
    }));
    syncAdvancedVisibility(currentMode());
    showMode(currentMode());
    claimPrompt && claimPrompt.addEventListener("change", updatePromptWarning);
    updatePromptWarning();
    runBtn.addEventListener("click", runAnalysis);
    accountsRemergeBtn && accountsRemergeBtn.addEventListener("click", remergeSelection);
    retryPacedBtn && retryPacedBtn.addEventListener("click", async () => {
        if (!lastDownloadJobId) return;
        retryPacedBtn.disabled = true;
        try {
            const r = await fetchJSON(
                `/api/jobs/${encodeURIComponent(lastDownloadJobId)}/retry`,
                {method: "POST", headers: {"Content-Type": "application/json"},
                 body: JSON.stringify({})});
            if (r.skipped) {
                progressWarn.textContent = "No 403s recorded - nothing to retry.";
                return;
            }
            retryPacedBtn.hidden = true;
            setLoading(true);
            lastDownloadJobId = r.download_job_id;
            await pollPipeline(r.download_job_id, r.analysis_job_id,
                               Number(countInput.value) || DEFAULT_COUNT);
        } catch (err) {
            progressWarn.textContent = err.message || "Retry failed.";
        } finally {
            retryPacedBtn.disabled = false;
            setLoading(false);
        }
    });
    showAllBtn && showAllBtn.addEventListener("click", openClaimsModal);
    claimsModalClose && claimsModalClose.addEventListener("click", closeClaimsModal);
    claimsModalBackdrop && claimsModalBackdrop.addEventListener("click", closeClaimsModal);
    accountsAllBtn && accountsAllBtn.addEventListener("click", () => {
        accountsFilterList.querySelectorAll("input[type=checkbox]")
            .forEach(b => { b.checked = true; });
        applyAccountFilter();
    });
    accountsNoneBtn && accountsNoneBtn.addEventListener("click", () => {
        accountsFilterList.querySelectorAll("input[type=checkbox]")
            .forEach(b => { b.checked = false; });
        applyAccountFilter();
    });
    groupSel.addEventListener("change", () => {
        if (!lastResult) return;
        renderClaims(filterClaimsByGroup(lastResult.claims || [], groupSel.value));
        renderNetwork(filterNetworkByGroup(lastResult.network || {nodes: [], edges: []}, groupSel.value));
    });

    async function runAnalysis() {
        if (!hashtags.length) {
            hashtagInput.focus();
            hashtagInput.placeholder = "Add at least one hashtag first";
            return;
        }

        const mode = currentMode();
        const networkTypes = networkTypeInputs.filter(cb => cb.checked).map(cb => cb.value);
        // Network layers only matter to the coordination analysis; the claims
        // mode never builds a graph, so do not block the run on them.
        if (mode === "coordination" && !networkTypes.length) {
            setMessage(claimsList, "Select at least one network type.");
            return;
        }

        const count = countInput.value.trim() === "" ? DEFAULT_COUNT : Number(countInput.value);
        if (!Number.isInteger(count) || count < MIN_COUNT || count > MAX_COUNT) {
            countInput.focus();
            setMessage(claimsList, `Videos per hashtag must be a whole number between ${MIN_COUNT} and ${MAX_COUNT}.`);
            return;
        }

        setLoading(true);
        // the account list belongs to the finished run; clear it while the new
        // one downloads rather than showing stale accounts beside empty claims
        if (accountsFilter) accountsFilter.hidden = true;
        if (accountsFilterList) accountsFilterList.innerHTML = "";
        lastClaimsData = null;
        lastFilteredClaims = [];
        if (showAllBtn) showAllBtn.hidden = true;
        setMessage(claimsList, "Submitting analysis...");
        setMessage(groupsList, "Waiting for analysis...");
        boardEmpty.style.display = "flex";
        boardEmpty.querySelector("span").textContent = "3 - analysis in progress…";
        statVideos.textContent = "-";
        statAccounts.textContent = "-";

        try {
            const submitData = await fetchJSON("/api/jobs/submit", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({
                    hashtags,
                    count,
                    mode,
                    backend: BACKEND,
                    model: claimModel ? claimModel.value : undefined,
                    prompt: claimPrompt ? claimPrompt.value : undefined,
                    merge: claimMerge ? claimMerge.checked : true,
                    network_types: networkTypes,
                    accounts: "all",
                    top_k_claims: 5,
                }),
            });

            // One combined poll rather than two independent ones. The analysis
            // job sits PENDING behind its dependency for the whole download, so
            // polling both made the button alternate between pending and
            // running; the pipeline is pending only until something starts.
            lastDownloadJobId = submitData.download_job_id;
            await pollPipeline(submitData.download_job_id,
                               submitData.analysis_job_id, count);

            if (mode === "claims") {
                lastAnalysisJobId = submitData.analysis_job_id;
                const data = await fetchJSON(
                    `/api/jobs/${submitData.analysis_job_id}/claims?top_n=${TOP_CLAIMS}`);
                renderClaimsOverview(data);
                statVideos.textContent = Number(data.n_videos || 0).toLocaleString("ro-RO");
                statAccounts.textContent = Number(data.n_accounts || 0).toLocaleString("ro-RO");
                return;
            }

            const result = await fetchJSON(`/api/jobs/${submitData.analysis_job_id}/result`);
            validateResult(result);
            lastResult = result;

            populateGroupSelect(result.groups || []);
            renderGroups(result.groups || []);
            renderClaims(result.claims || []);
            renderNetwork(result.network || {nodes: [], edges: []});
            statVideos.textContent = Number(result.n_videos || 0).toLocaleString("ro-RO");
            statAccounts.textContent = Number(result.n_accounts || 0).toLocaleString("ro-RO");
        } catch (error) {
            lastResult = null;
            setMessage(claimsList, error.message || "Analysis failed.");
            setMessage(groupsList, "No results available.");
            boardEmpty.style.display = "flex";
            boardEmpty.querySelector("span").textContent = "Analysis failed — fix the error and run again.";
        } finally {
            setLoading(false);
        }
    }

    async function fetchJSON(url, options = {}) {
        const response = await fetch(url, options);
        let data;
        try {
            data = await response.json();
        } catch {
            throw new Error(`Server returned HTTP ${response.status}.`);
        }
        if (!response.ok) throw new Error(data.error || `Request failed (HTTP ${response.status}).`);
        return data;
    }


    const PHASE_LABEL = {
        downloading: "downloading", transcribing: "transcribing",
        extracting: "extracting claims", merging: "merging claims", done: "done",
    };

    function showProgress(open) {
        if (!progressPanel) return;
        progressPanel.hidden = !open;
    }

    function renderProgress(p) {
        if (!progressSteps) return;
        const order = p.phases || ["downloading", "transcribing", "extracting", "merging"];
        const current = order.indexOf(p.phase);
        [...progressSteps.querySelectorAll(".progress-step")].forEach(step => {
            const idx = order.indexOf(step.dataset.phase);
            const isNow = idx === current;
            const isPast = current === -1 || idx < current;   // -1 => done
            step.classList.toggle("is-active", isNow);
            step.classList.toggle("is-done", isPast);
            const count = step.querySelector("[data-count]");
            const fill = step.querySelector(".progress-step__bar i");
            let pct = isPast ? 100 : 0;
            if (isNow && p.total > 0) pct = Math.min(100, Math.round(100 * p.done / p.total));
            if (fill) fill.style.width = `${pct}%`;
            if (!count) return;
            if (isNow) count.textContent = p.total > 0 ? `${p.done} / ${p.total}` : "starting…";
            else if (isPast) count.textContent = "done";
            else count.textContent = "—";
        });
    }

    async function pollPipeline(downloadId, analysisId, count) {
        const started = Date.now();
        const query = `analysis_id=${encodeURIComponent(analysisId)}&count=${count}`;
        showProgress(true);

        while (Date.now() - started < POLL_TIMEOUT_MS) {
            const p = await fetchJSON(
                `/api/jobs/${encodeURIComponent(downloadId)}/progress?${query}`);
            const state = String(p.state || "").toUpperCase();

            if (state === "FAILED") {
                throw new Error(
                    `Pipeline failed (download ${p.download_state}, analysis ${p.analysis_state}).`);
            }
            renderProgress(p);
            // Scraping runs unpaced: it is ~3x faster and usually costs
            // nothing. 403s mean TikTok is throttling us, and only then is a
            // slow paced retry worth offering.
            const blocked = Number(p.forbidden || 0);
            if (progressWarn) {
                progressWarn.hidden = !blocked;
                progressWarn.textContent = blocked
                    ? `${blocked} downloads refused by TikTok (403). A paced retry may recover them.`
                    : "";
            }
            if (retryPacedBtn) retryPacedBtn.hidden = !blocked;
            const elapsed = Math.round((Date.now() - started) / 1000);
            if (progressState) {
                progressState.textContent = state === "PENDING"
                    ? `queued on the cluster · ${elapsed}s`
                    : `${PHASE_LABEL[p.phase] || p.phase} · ${elapsed}s`;
            }
            // The button shows the pipeline state, not either job's: pending
            // only while nothing has started, running from then on.
            runBtn.querySelector(".run-btn__label").textContent =
                state === "PENDING"
                    ? `Pending · ${elapsed}s`
                    : `Running · ${PHASE_LABEL[p.phase] || p.phase} · ${elapsed}s`;

            if (state === "COMPLETED") { showProgress(false); return; }
            await new Promise(resolve => setTimeout(resolve, POLL_INTERVAL_MS));
        }
        throw new Error("Analysis timed out while waiting for the cluster job.");
    }

    function setLoading(loading) {
        runBtn.classList.toggle("is-loading", loading);
        runBtn.disabled = loading;
        if (!loading) runBtn.querySelector(".run-btn__label").textContent = "Run analysis";
    }

    function populateGroupSelect(groups) {
        groupSel.replaceChildren();
        const all = document.createElement("option");
        all.value = "all";
        all.textContent = "all nodes";
        groupSel.appendChild(all);

        groups.forEach(group => {
            const option = document.createElement("option");
            option.value = String(group.id);
            option.textContent =
                `group ${group.id}${group.coordinated ? " (suspect)" : ""} — ${group.size} accounts`;
            groupSel.appendChild(option);
        });
    }

    function accountsInGroup(groupId) {
        if (groupId === "all" || !lastResult) return null;
        const group = (lastResult.groups || []).find(g => String(g.id) === String(groupId));
        return group ? new Set(group.accounts || []) : null;
    }

    function filterClaimsByGroup(claims, groupId) {
        const allowed = accountsInGroup(groupId);
        if (!allowed) return claims;

        return claims
            .map(claim => {
                const accounts = (claim.accounts || []).filter(account => allowed.has(account));
                return {...claim, accounts, frequency: accounts.length};
            })
            .filter(claim => claim.frequency > 0)
            .sort((a, b) => b.frequency - a.frequency);
    }

    function filterNetworkByGroup(network, groupId) {
        const allowed = accountsInGroup(groupId);
        if (!allowed) return network;
        const nodes = (network.nodes || []).filter(node => allowed.has(node.id));
        const nodeIds = new Set(nodes.map(node => node.id));
        return {
            nodes,
            edges: (network.edges || []).filter(edge => nodeIds.has(edge.source) && nodeIds.has(edge.target)),
        };
    }

    function renderGroups(groups) {
        groupsList.replaceChildren();
        if (!groups.length) {
            setMessage(groupsList, "No coordinated group detected.");
            return;
        }

        groups.forEach(group => {
            const li = document.createElement("li");
            const row = document.createElement("div");
            row.className = "group-row";

            const name = document.createElement("span");
            name.textContent = `group ${group.id} — ${group.size} accounts`;

            const badge = document.createElement("span");
            const badgeText = group.coordinated ? "coordinated" : "organic";
            badge.className = `group-row__badge ${badgeText}`;
            badge.textContent = badgeText;

            row.append(name, badge);

            const accounts = document.createElement("div");
            accounts.className = "group-accounts";
            const values = group.accounts || [];
            accounts.textContent = values.slice(0, 8).join(", ") + (values.length > 8 ? "…" : "");

            li.append(row, accounts);
            groupsList.appendChild(li);
        });
    }

    function renderClaims(claims) {
        claimsList.replaceChildren();
        if (!claims.length) {
            setMessage(claimsList, "No claim in the current selection.");
            return;
        }

        claims.forEach(claim => {
            const li = document.createElement("li");
            const title = document.createElement("span");
            title.textContent = claim.claim || "Unnamed claim";

            const frequency = document.createElement("span");
            frequency.className = "claim-row__freq";
            frequency.textContent = `x${Number(claim.frequency || 0)}`;
            title.appendChild(frequency);

            const accounts = document.createElement("span");
            accounts.className = "claim-row__accounts";
            const values = claim.accounts || [];
            accounts.textContent = values.slice(0, 6).join(", ") + (values.length > 6 ? "…" : "");

            li.append(title, accounts);
            claimsList.appendChild(li);
        });
    }

    function showMode(mode) {
        const claimsMode = mode === "claims";
        if (claimsOverview) claimsOverview.hidden = !claimsMode;
        if (boardPanel) boardPanel.hidden = claimsMode;
    }

    function selectedAccounts() {
        if (!accountsFilterList) return null;
        const boxes = [...accountsFilterList.querySelectorAll("input[type=checkbox]")];
        if (!boxes.length) return null;
        return new Set(boxes.filter(b => b.checked).map(b => b.value));
    }

    function renderAccountsFilter(data) {
        if (!accountsFilterList) return;
        // Every account whose videos yielded a usable transcript, including
        // those that produced no claims - they were analysed and found to say
        // nothing checkable, which is a result, not an absence.
        const perAccount = data.per_account || {};
        const names = Object.keys(perAccount)
            .sort((a, b) => a.localeCompare(b, "ro", {sensitivity: "base"}));
        accountsFilterList.innerHTML = "";
        names.forEach(name => {
            const n = (perAccount[name] || []).length;
            const label = document.createElement("label");
            label.className = "account-pick" + (n ? "" : " is-empty");
            const box = document.createElement("input");
            box.type = "checkbox";
            box.value = name;
            box.checked = true;
            box.addEventListener("change", applyAccountFilter);
            const text = document.createElement("span");
            text.textContent = "@" + name;
            const count = document.createElement("span");
            count.className = "account-pick__count";
            count.textContent = n ? String(n) : "0";
            count.title = n ? `${n} claims` : "analysed, produced no claims";
            label.append(box, text, count);
            accountsFilterList.appendChild(label);
        });
        if (accountsFilter) accountsFilter.hidden = names.length === 0;
    }

    function applyAccountFilter() {
        if (!lastClaimsData) return;
        const allowed = selectedAccounts();
        const all = lastClaimsData.claims || [];
        // Clusters are cliques under complete linkage: every pair inside one
        // was accepted by the judge, so any subset of it is still a valid
        // merge and can be filtered without re-running the judge.
        const claims = !allowed ? all : all
            .map(c => {
                const accounts = (c.accounts || []).filter(a => allowed.has(a));
                return {...c, accounts, frequency: accounts.length};
            })
            .filter(c => c.frequency > 0)
            .sort((a, b) => b.frequency - a.frequency
                || (b.n_mentions || 0) - (a.n_mentions || 0));

        const total = accountsFilterList
            ? accountsFilterList.querySelectorAll("input[type=checkbox]").length : 0;
        const picked = allowed ? allowed.size : total;
        if (accountsFilterMeta) {
            accountsFilterMeta.textContent = picked === total
                ? `${total} accounts`
                : `${picked} of ${total} selected`;
        }
        renderClaimRows(claims, picked, total);
    }

    function renderClaimRows(claims, picked, total) {
        const data = lastClaimsData || {};
        const f = data.funnel;
        const filtered = picked !== undefined && picked !== total;
        const head = claims.length
            ? `${claims.length} claims`
              + (filtered ? ` from ${picked} of ${total} accounts`
                          : ` · ${data.n_accounts} accounts · ${data.n_videos} videos`)
            : (filtered ? "no claims from the selected accounts"
                        : "no verifiable claims found");
        claimsOverviewMeta.textContent = f && !filtered
            ? `${head} — of ${f.scraped} scraped, ${f.no_usable_speech} had no usable speech, `
              + `${f.analysed} were analysed, ${f.with_claims} produced claims`
            : head;
        claimsOverviewList.innerHTML = "";
        lastFilteredClaims = claims;
        if (showAllBtn) showAllBtn.hidden = claims.length <= TOP_IN_PAGE;
        if (!claims.length) {
            setMessage(claimsOverviewList, filtered
                ? "None of the selected accounts asserted a claim."
                : "No verifiable claims were extracted.");
            return;
        }
        // Only the top few in the page; the rest live behind "Show all claims".
        // Ranking is by distinct accounts, and past the first handful almost
        // every cluster sits at one account - that tail is the claim
        // inventory, not a coordination signal, so it should not dominate.
        renderClaimList(claims.slice(0, TOP_IN_PAGE), claimsOverviewList);
        if (showAllBtn && claims.length > TOP_IN_PAGE) {
            showAllBtn.textContent = `Show all claims (${claims.length})`;
        }
    }

    async function remergeSelection() {
        const allowed = selectedAccounts();
        if (!lastAnalysisJobId || !allowed || !allowed.size) return;
        const btn = accountsRemergeBtn;
        const label = btn.textContent;
        btn.disabled = true;
        btn.textContent = "re-merging…";
        try {
            // Filtering the existing clusters is instant but can only ever
            // under-merge: a claim excluded from the selection may have been
            // blocking two groups from combining. A real re-merge re-runs the
            // judge over the subset, so new groups can form.
            const sub = await fetchJSON(
                `/api/jobs/${encodeURIComponent(lastAnalysisJobId)}/remerge`, {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({accounts: [...allowed]}),
                });
            const started = Date.now();
            while (Date.now() - started < POLL_TIMEOUT_MS) {
                const st = await fetchJSON(
                    `/api/jobs/${encodeURIComponent(sub.analysis_job_id)}/status`);
                const status = String(st.status || "").toUpperCase();
                if (status === "COMPLETED") break;
                if (["FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL",
                     "OUT_OF_MEMORY"].includes(status)) {
                    throw new Error(`Re-merge finished with status ${status}.`);
                }
                btn.textContent = `re-merging… ${Math.round((Date.now() - started) / 1000)}s`;
                await new Promise(r => setTimeout(r, POLL_INTERVAL_MS));
            }
            const data = await fetchJSON(
                `/api/jobs/${encodeURIComponent(sub.analysis_job_id)}/claims?top_n=${TOP_CLAIMS}`);
            lastAnalysisJobId = sub.analysis_job_id;
            renderClaimsOverview(data);
        } catch (err) {
            setMessage(claimsOverviewList, err.message || "Re-merge failed.");
        } finally {
            btn.disabled = false;
            btn.textContent = label;
        }
    }

    function openClaimsModal() {
        if (!claimsModal || !lastFilteredClaims.length) return;
        const data = lastClaimsData || {};
        const total = data.total_claims || lastFilteredClaims.length;
        claimsModalMeta.textContent = lastFilteredClaims.length < total
            ? `${lastFilteredClaims.length} shown of ${total} merged claims`
            : `${lastFilteredClaims.length} merged claims`;
        claimsModalList.innerHTML = "";
        renderClaimList(lastFilteredClaims, claimsModalList);
        claimsModal.hidden = false;
        document.body.classList.add("is-modal-open");
        claimsModalClose && claimsModalClose.focus();
    }

    function closeClaimsModal() {
        if (!claimsModal || claimsModal.hidden) return;
        claimsModal.hidden = true;
        document.body.classList.remove("is-modal-open");
        showAllBtn && showAllBtn.focus();
    }

    function renderClaimsOverview(data) {
        lastClaimsData = data;
        renderAccountsFilter(data);
        applyAccountFilter();
    }

    function renderClaimList(claimsIn, target) {
        const claims = claimsIn;
        const listEl = target || claimsOverviewList;
        claims.forEach((c, i) => {
            const li = document.createElement("li");
            li.className = "claim-row";

            const rank = document.createElement("span");
            rank.className = "claim-row__rank";
            rank.textContent = String(i + 1);

            const body = document.createElement("div");
            const text = document.createElement("div");
            text.className = "claim-row__text";
            text.textContent = c.claim || "";

            // Frequency counts DISTINCT accounts: one account repeating itself
            // is not coordination, several accounts agreeing is.
            const accounts = c.accounts || [];
            const shared = (c.frequency || accounts.length) > 1;

            const meta = document.createElement("div");
            meta.className = "claim-row__meta";
            meta.textContent = shared
                ? `asserted by ${accounts.length} accounts`
                : "asserted by 1 account";

            const tags = document.createElement("div");
            tags.className = "claim-row__accounts";
            accounts.forEach(a => {
                const tag = document.createElement("span");
                tag.className = "account-tag" + (shared ? " is-shared" : "");
                tag.textContent = "@" + a;
                tags.appendChild(tag);
            });

            body.append(text, meta, tags);

            const badge = document.createElement("span");
            badge.className = "claim-row__freq" + ((c.frequency || 0) > 1 ? " is-shared" : "");
            badge.textContent = "×" + (c.frequency || 1);

            li.append(rank, body, badge);
            listEl.appendChild(li);
        });
    }

    function renderNetwork(network) {
        if (activeSimulation) {
            activeSimulation.stop();
            activeSimulation = null;
        }
        svg.selectAll("*").remove();

        const nodes = (network.nodes || []).map(node => ({...node}));
        const nodeIds = new Set(nodes.map(node => node.id));
        const edges = (network.edges || [])
            .filter(edge => nodeIds.has(edge.source) && nodeIds.has(edge.target))
            .map(edge => ({...edge}));

        if (!nodes.length) {
            boardEmpty.style.display = "flex";
            boardEmpty.querySelector("span").textContent = "No account in the current selection.";
            return;
        }

        boardEmpty.style.display = "none";

        const width = 640;
        const height = 420;
        const padding = 14;

        activeSimulation = d3.forceSimulation(nodes)
            .force("link", d3.forceLink(edges).id(d => d.id).distance(46).strength(.35))
            .force("charge", d3.forceManyBody().strength(-70).distanceMax(220))
            .force("center", d3.forceCenter(width / 2, height / 2))
            .force("collide", d3.forceCollide(9))
            .stop();

        for (let i = 0; i < 220; i++) activeSimulation.tick();

        nodes.forEach(node => {
            node.x = Math.max(padding, Math.min(width - padding, Number.isFinite(node.x) ? node.x : width / 2));
            node.y = Math.max(padding, Math.min(height - padding, Number.isFinite(node.y) ? node.y : height / 2));
        });

        svg.append("g")
            .attr("aria-hidden", "true")
            .selectAll("line")
            .data(edges)
            .join("line")
            .attr("class", edge => edge.coordinated ? "thread-line" : "organic-line")
            .attr("x1", edge => edge.source.x).attr("y1", edge => edge.source.y)
            .attr("x2", edge => edge.target.x).attr("y2", edge => edge.target.y);

        svg.append("g")
            .selectAll("circle")
            .data(nodes)
            .join("circle")
            .attr("class", node => `node-pin ${node.coordinated ? "coordinated" : "organic"}`)
            .attr("r", node => node.coordinated ? 6 : 4.5)
            .attr("cx", node => node.x).attr("cy", node => node.y)
            .append("title")
            .text(node => `${node.id}${node.coordinated ? " (coordinated)" : ""}`);
    }

    function validateResult(result) {
        if (!result || typeof result !== "object") throw new Error("Analysis returned an invalid result.");
        if (!result.network || !Array.isArray(result.network.nodes) || !Array.isArray(result.network.edges)) {
            throw new Error("Analysis result is missing the network.");
        }
        if (!Array.isArray(result.groups) || !Array.isArray(result.claims)) {
            throw new Error("Analysis result is missing groups or claims.");
        }
    }

    // Avoid stale results when the user changes analysis parameters.
    [...networkTypeInputs, countInput].forEach(input => {
        input.addEventListener("change", () => {
            if (!lastResult) return;
            boardEmpty.style.display = "flex";
            boardEmpty.querySelector("span").textContent =
                "Parameters changed — run the analysis again to refresh the evidence board.";
        });
    });
})();
