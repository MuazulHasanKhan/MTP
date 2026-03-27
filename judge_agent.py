"""
Judge Agent - periodically revises thematic boundaries produced by Agent_0_v2.

The judge reads the Excel file that Agent_0 writes to, sends all current
segments to the LLM and asks whether any boundaries should be merged or
relabelled.  Accepted revisions are written back to the same Excel file so
that downstream agents (Agent_1, Agent_2) always operate on the best
available segmentation.

Integration
-----------
    from judge_agent import BoundaryJudge

    judge = BoundaryJudge(excel_path, review_every=5)
    # After each segment is written:
    judge.notify_segment_added()
    # At end of stream:
    judge.run_final_review()
"""

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from openpyxl import load_workbook, Workbook
from openpyxl.styles import Font, Alignment
from agent_0_v2 import _excel_lock
import json
import re
import os
import threading
import uuid


class BoundaryJudge:
    """
    Periodically reviews and revises segment boundaries in the shared Excel
    file.

    Parameters
    ----------
    excel_path : str
        Path to the Excel workbook written by Agent_0_v2.
    review_every : int
        Trigger a review every *review_every* new segments (default 5).
    auto_review : bool
        When True (default) reviews are triggered automatically when
        ``notify_segment_added`` is called.  Set to False to only run
        reviews manually via ``run_review`` / ``run_final_review``.
    reprocess_callback : callable or None
        ``callback(segment_id, seg_data)`` invoked for every segment whose
        text changed (merge).  Used by the orchestrator to re-run
        Agent_1 -> Agent_2.
    """

    def __init__(self, excel_path, review_every=5, auto_review=True,
                 reprocess_callback=None):
        self.excel_path = excel_path
        self.review_every = review_every
        self.auto_review = auto_review
        self.reprocess_callback = reprocess_callback

        self.llm = ChatOllama(model="llama3", temperature=0)
        self._segments_since_last_review = 0
        self._review_count = 0

        # Prevents two reviews from running at the same time
        self._reviewing = threading.Lock()
        # Track background review thread so we can join it before exit
        self._review_thread = None
        self._thread_lock = threading.Lock()

        # Callable set by the orchestrator so the judge can wait for
        # in-flight Agent_1/2 futures before reading Excel.
        self.wait_for_pending = None



    def notify_segment_added(self):
        """Call after Agent_0 writes a new segment row to Excel."""
        self._segments_since_last_review += 1
        if self.auto_review and self._segments_since_last_review >= self.review_every:
            self._segments_since_last_review = 0
            self._review_count += 1
            # Run review in a background thread so the main event loop is
            # never blocked by drain_futures + LLM call.
            t = threading.Thread(
                target=self._run_review,
                kwargs={"drain": False},
                daemon=False,
            )
            with self._thread_lock:
                self._review_thread = t
            t.start()

    def run_final_review(self):
        """Run one last review at end-of-stream, regardless of counters."""
        # Wait for any background review thread to finish first
        with self._thread_lock:
            t = self._review_thread
        if t is not None:
            t.join()
        self._segments_since_last_review = 0
        self._review_count += 1
        self._run_review(drain=True)

    def run_review(self):
        """Manually trigger a review."""
        self._segments_since_last_review = 0
        self._review_count += 1
        self._run_review(drain=True)

    # ------------------------------------------------------------------
    # Reading / writing the Excel file  (use _excel_lock from agent_0_v2)
    # ------------------------------------------------------------------

    def _read_segments(self):
        """Return a list of dicts from the Excel file (skip header)."""
        if not os.path.exists(self.excel_path):
            return []
        with _excel_lock:
            wb = load_workbook(self.excel_path, read_only=True)
            ws = wb.active
            segments = []
            for row_idx, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=1):
                cells = tuple(row)
                # Pad to 7 columns so indexing never fails on sparse rows
                cells = cells + (None,) * max(0, 7 - len(cells))
                if cells[0] is None:
                    continue
                segments.append({
                    "row": row_idx,
                    "label": str(cells[0]),
                    "start": float(cells[1]) if cells[1] is not None else 0.0,
                    "end": float(cells[2]) if cells[2] is not None else 0.0,
                    "text": str(cells[3]) if cells[3] is not None else "",
                    "agent1_topics": str(cells[4]) if cells[4] is not None else "",
                    "agent2_resources": str(cells[5]) if cells[5] is not None else "",
                    "segment_id": str(cells[6]) if cells[6] is not None else "",
                })
            wb.close()
        return segments

    # ------------------------------------------------------------------
    # Core review logic
    # ------------------------------------------------------------------

    def _run_review(self, drain=True):
        # Prevent overlapping reviews
        if not self._reviewing.acquire(blocking=False):
            print("[Judge] Review already in progress, skipping.", flush=True)
            return
        try:
            self._run_review_inner(drain)
        finally:
            self._reviewing.release()

    def _run_review_inner(self, drain):
        # Wait for any in-flight Agent_1/2 writes so we read consistent data
        if drain and self.wait_for_pending:
            self.wait_for_pending()

        segments = self._read_segments()
        if len(segments) < 2:
            print(f"[Judge] Review #{self._review_count}: only {len(segments)} segment(s), nothing to revise.", flush=True)
            return

        # Only send a short preview to the LLM; full transcript stays in the
        # segment dicts and is written back to Excel as-is.
        seg_lines = []
        for i, s in enumerate(segments, 1):
            preview = s["text"][:300]
            seg_lines.append(
                f'Segment {i}: [{s["start"]:.0f}s - {s["end"]:.0f}s] '
                f'Label: "{s["label"]}"  Text preview: "{preview}"'
            )
        segments_block = "\n".join(seg_lines)

        system_prompt = (
            "You are a quality-control judge reviewing thematic segmentation of a lecture transcript. "
            "Your job is to decide whether any segment boundaries should be MERGED or RELABELLED "
            "to produce a cleaner, more accurate segmentation.\n"
            "Return ONLY a JSON object. No markdown fences, no explanation."
        )

        human_prompt = (
            "Below are the current segment boundaries produced by an automated segmenter.\n\n"
            + segments_block + "\n\n"
            "Review these segments and return a JSON object with the following structure:\n"
            "{\n"
            '  "actions": [\n'
            '    {"type": "keep", "segment": <1-based index>},\n'
            '    {"type": "merge", "segments": [<idx1>, <idx2>, ...], "new_label": "<label>"},\n'
            '    {"type": "relabel", "segment": <idx>, "new_label": "<label>"}\n'
            "  ]\n"
            "}\n\n"
            "Rules:\n"
            "- If two adjacent segments clearly cover the same topic, merge them.\n"
            "- If a label is vague or misleading, relabel it.\n"
            "- If a segment looks fine, use \"keep\".\n"
            "- Every original segment index must appear in exactly one action.\n"
            "- Return ONLY the JSON, no extra text."
        )

        print(f"\n[Judge] Review #{self._review_count}: analysing {len(segments)} segments ...", flush=True)

        try:
            response = self.llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ])
        except Exception as e:
            print(f"[Judge] LLM call failed: {e}", flush=True)
            return

        actions = self._parse_response(response.content)
        if actions is None:
            print("[Judge] Could not parse LLM response - keeping current segments.", flush=True)
            return

        # Check whether the LLM actually requested any changes
        has_changes = any(a.get("type") in ("merge", "relabel") for a in actions)
        if not has_changes:
            print("[Judge] No changes needed.", flush=True)
            return

        # Apply edits surgically so concurrent Agent_1/2 writes and new
        # Agent_0 rows are never lost.
        changed = self._apply_surgical_edits(segments, actions)

        if changed and self.reprocess_callback:
            for seg_id, seg_data in changed:
                print(f'[Judge] Re-triggering Agent_1->2 for segment {seg_id[:8]}: '
                      f'"{ seg_data["segment_label"]}"', flush=True)
                self.reprocess_callback(seg_id, seg_data)

    # ------------------------------------------------------------------
    # Surgical Excel edits (avoids full-overwrite data loss)
    # ------------------------------------------------------------------

    def _apply_surgical_edits(self, old_segments, actions):
        """Apply actions directly to Excel cells without full file overwrite.

        This prevents data from being lost when Agent_1/2 update columns 5/6
        or Agent_0 appends new rows while the judge's LLM call is running.

        Returns a list of ``(segment_id, seg_data)`` for merged segments that
        need reprocessing by Agent_1/Agent_2.
        """
        # Map 1-based segment index to Excel row (header is row 1)
        idx_to_excel_row = {}
        for i, seg in enumerate(old_segments, 1):
            idx_to_excel_row[i] = seg["row"] + 1  # seg["row"] is 1-based offset from header

        with _excel_lock:
            wb = load_workbook(self.excel_path)
            ws = wb.active

            rows_to_delete = set()
            merge_info = []  # (segment_id, label, text, start, end)

            def _sort_key(a):
                if a.get("type") == "merge":
                    return min(a.get("segments", [0]))
                return a.get("segment", 0)

            consumed = set()

            for action in sorted(actions, key=_sort_key):
                atype = action.get("type")

                if atype == "keep":
                    consumed.add(action.get("segment"))

                elif atype == "relabel":
                    idx = action.get("segment")
                    if idx in consumed or idx not in idx_to_excel_row:
                        continue
                    consumed.add(idx)
                    excel_row = idx_to_excel_row[idx]
                    ws.cell(row=excel_row, column=1, value=action.get("new_label", ""))
                    print(f"[Judge] Relabelled row {excel_row - 1}", flush=True)

                elif atype == "merge":
                    idxs = sorted(action.get("segments", []))
                    valid = [i for i in idxs
                             if i in idx_to_excel_row and i not in consumed]
                    if len(valid) < 2:
                        for i in valid:
                            consumed.add(i)
                        continue
                    for i in valid:
                        consumed.add(i)

                    excel_rows = [idx_to_excel_row[i] for i in valid]
                    primary_row = min(excel_rows)

                    # Read fresh cell values (includes any Agent_1/2 writes
                    # that landed while the LLM was thinking)
                    texts = []
                    min_start = float("inf")
                    max_end = 0
                    for r in sorted(excel_rows):
                        t = ws.cell(row=r, column=4).value
                        texts.append(str(t) if t else "")
                        s = ws.cell(row=r, column=2).value
                        e = ws.cell(row=r, column=3).value
                        if s is not None:
                            min_start = min(min_start, float(s))
                        if e is not None:
                            max_end = max(max_end, float(e))

                    new_label = (action.get("new_label", "")
                                 or str(ws.cell(row=primary_row, column=1).value or ""))
                    merged_text = " ".join(t for t in texts if t)

                    # New UUID for the merged segment — old in-flight
                    # pipelines carrying the old UUID will harmlessly skip.
                    new_seg_id = str(uuid.uuid4())

                    # Update the primary (top-most) row
                    ws.cell(row=primary_row, column=1, value=new_label)
                    ws.cell(row=primary_row, column=2, value=min_start)
                    ws.cell(row=primary_row, column=3, value=max_end)
                    ws.cell(row=primary_row, column=4, value=merged_text)
                    ws.cell(row=primary_row, column=5, value="")  # clear — will be reprocessed
                    ws.cell(row=primary_row, column=6, value="")
                    ws.cell(row=primary_row, column=7, value=new_seg_id)

                    # Mark secondary rows for deletion
                    for r in excel_rows:
                        if r != primary_row:
                            rows_to_delete.add(r)

                    merge_info.append((new_seg_id, new_label, merged_text,
                                       min_start, max_end))

                    print(f"[Judge] Merged {len(excel_rows)} rows into Excel row {primary_row}",
                          flush=True)

            # Delete from bottom to top so row indices above stay stable
            for r in sorted(rows_to_delete, reverse=True):
                ws.delete_rows(r)

            wb.save(self.excel_path)

        result = []
        for (seg_id, label, text, start, end) in merge_info:
            result.append((seg_id, {
                "segment_label": label,
                "segment_text": text,
                "start_time": start,
                "end_time": end,
                "segment_id": seg_id,
            }))

        return result

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_response(self, text):
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            obj = json.loads(match.group())
            if "actions" in obj and isinstance(obj["actions"], list):
                return obj["actions"]
        except (json.JSONDecodeError, ValueError):
            pass
        return None
