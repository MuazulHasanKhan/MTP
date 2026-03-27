from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
import time
import threading
import uuid
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, Alignment
import os
import json
import re

# Module-level lock so concurrent threads never corrupt the Excel file
_excel_lock = threading.Lock()


def update_excel_row(excel_path, segment_id, agent1_topics=None, agent2_resources=None):
    """Update a row in the Excel file by looking up its segment_id (column 7).

    If the segment_id is no longer present (e.g. the judge merged/deleted the
    row), the update is silently skipped — the judge's reprocess callback will
    handle the merged row with a new segment_id.
    """
    with _excel_lock:
        try:
            wb = load_workbook(excel_path)
            ws = wb.active

            # Find the row whose column 7 matches segment_id
            target_row = None
            for r in range(2, ws.max_row + 1):
                if str(ws.cell(row=r, column=7).value or "") == segment_id:
                    target_row = r
                    break

            if target_row is None:
                wb.close()
                print(f"⏭️  Segment {segment_id[:8]} no longer in Excel (merged/deleted), skipping update.")
                return

            if agent1_topics is not None:
                topics_str = json.dumps(agent1_topics, ensure_ascii=False) if isinstance(agent1_topics, (list, dict)) else str(agent1_topics)
                ws.cell(row=target_row, column=5, value=topics_str)

            if agent2_resources is not None:
                resources_str = json.dumps(agent2_resources, ensure_ascii=False, indent=2) if isinstance(agent2_resources, dict) else str(agent2_resources)
                ws.cell(row=target_row, column=6, value=resources_str)

            wb.save(excel_path)
            print(f"📝 Updated segment {segment_id[:8]} in Excel: {excel_path}")
        except Exception as e:
            print(f"❌ Error updating segment {segment_id[:8]}: {e}")
            raise


def write_to_excel(segment_data, excel_path="agent_outputs.xlsx"):
    """Write segment data to Excel file with specified columns"""
    with _excel_lock:
        if os.path.exists(excel_path):
            try:
                wb = load_workbook(excel_path)
                ws = wb.active
            except Exception:
                wb = Workbook()
                ws = wb.active
                ws.append(["Predicted Theme", "Start Time (s)", "End Time (s)", "Segment Text", "Agent 1 Topics", "Agent 2 Resources", "Segment ID"])
                for cell in ws[1]:
                    cell.font = Font(bold=True)
                    cell.alignment = Alignment(horizontal='center')
        else:
            wb = Workbook()
            ws = wb.active
            ws.append(["Predicted Theme", "Start Time (s)", "End Time (s)", "Segment Text", "Agent 1 Topics", "Agent 2 Resources", "Segment ID"])
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.alignment = Alignment(horizontal='center')
        
        # Generate a segment_id if not provided
        seg_id = segment_data.get('segment_id') or str(uuid.uuid4())
        ws.append([
            segment_data.get('segment_label', 'N/A'),
            segment_data.get('start_time', 0),
            segment_data.get('end_time', 0),
            segment_data.get('segment_text', ''),
            segment_data.get('agent1_topics', ''),
            segment_data.get('agent2_resources', ''),
            seg_id,
        ])
        
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except Exception:
                    pass
            adjusted_width = min(max_length + 2, 100)
            ws.column_dimensions[column_letter].width = adjusted_width
        
        wb.save(excel_path)
        print(f"📊 Data written to Excel: {excel_path}")


class ThematicSegmenter:
    """
    LLama3-based thematic segmenter.

    Instead of comparing consecutive chunk embeddings via cosine similarity,
    this version buffers timestamped chunks and sends them to LLama3 in a
    single call.  The LLM returns boundary timestamps together with thematic
    labels, leveraging the full context of the buffered transcript.
    """

    def __init__(self, max_context_chars=6000, excel_output_path="agent_outputs.xlsx"):
        self.llm = ChatOllama(model="llama3", temperature=0)
        self.max_context_chars = max_context_chars
        self.excel_output_path = excel_output_path

        # Buffer of incoming chunks: list of {start, end, text}
        self.chunk_buffer = []
        self.total_buffer_chars = 0

        # Segments detected by LLM but not yet returned to caller
        self.pending_segments = []

        self.global_start_time = time.time()

    # ------------------------------------------------------------------
    # Public API (same contract as the original ThematicSegmenter)
    # ------------------------------------------------------------------

    def process_chunk(self, chunk: str, chunk_start_time=None, chunk_end_time=None):
        """
        Accept a new transcript chunk with its timestamps.

        Returns a segment_data dict when a completed segment is available,
        or None otherwise.  When a single LLM call produces multiple
        segments, the extras are queued in ``pending_segments`` and drained
        on subsequent calls.
        """
        chunk = chunk.strip()

        # Drain pending segments first (even on empty input)
        if not chunk:
            if self.pending_segments:
                return self.pending_segments.pop(0)
            return None

        self.chunk_buffer.append({
            "start": chunk_start_time if chunk_start_time is not None else 0,
            "end": chunk_end_time if chunk_end_time is not None else 0,
            "text": chunk,
        })
        self.total_buffer_chars += len(chunk)

        # Return any already-queued segment immediately
        if self.pending_segments:
            return self.pending_segments.pop(0)

        # Trigger LLM boundary detection when buffer is large enough
        if self.total_buffer_chars >= self.max_context_chars:
            return self._run_boundary_detection(is_final=False)

        return None

    def flush_remaining(self):
        """
        Call at end-of-stream to flush all remaining buffered chunks.

        Returns a list of segment_data dicts (may be empty).
        """
        results = []

        # Process whatever is left in the buffer
        if self.chunk_buffer:
            first = self._run_boundary_detection(is_final=True)
            if first:
                results.append(first)
            # Drain any queued segments
            results.extend(self.pending_segments)
            self.pending_segments = []

        return results

    def reset_state(self):
        """Reset the segmenter state (useful for processing new streams)"""
        self.chunk_buffer = []
        self.total_buffer_chars = 0
        self.pending_segments = []
        self.global_start_time = time.time()
        print("🔄 Segmenter state reset", flush=True)

    def get_current_segment_info(self):
        """Get information about the current segment being built"""
        preview = " ".join(c["text"] for c in self.chunk_buffer)[:100]
        return {
            "current_length": self.total_buffer_chars,
            "num_chunks": len(self.chunk_buffer),
            "preview": (preview + "...") if self.chunk_buffer else "",
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _format_transcript(self, chunks):
        """Format chunks as timestamped lines for the LLM prompt."""
        lines = []
        for c in chunks:
            lines.append(f"[{c['start']:.0f}s-{c['end']:.0f}s]: {c['text']}")
        return "\n".join(lines)

    def _run_boundary_detection(self, is_final=False):
        """
        Send the buffered transcript to LLama3 and ask for thematic
        boundaries + labels.

        Returns the first completed segment (dict) or None.
        Remaining segments are queued in ``self.pending_segments``.
        """
        if not self.chunk_buffer:
            return None

        transcript_block = self._format_transcript(self.chunk_buffer)

        system_prompt = (
            "You are a thematic segmentation assistant analyzing lecture transcripts. "
            "Given timestamped transcript chunks, identify where the topic or theme changes significantly. "
            "Return ONLY a JSON array — no explanation, no markdown fences, no extra text."
        )

        human_prompt = (
            "Analyze this lecture transcript and identify thematic boundaries.\n"
            "Each line is formatted as [start_time-end_time]: transcribed text.\n\n"
            f"Transcript:\n{transcript_block}\n\n"
            "Return a JSON array of segment boundaries. Each entry marks where a NEW topic/theme begins:\n"
            '[\n  {"timestamp": <start_second_of_new_topic>, "label": "<4-10 word thematic label>"}\n]\n\n'
            "Rules:\n"
            "- The first entry MUST have the timestamp of the very first chunk.\n"
            "- Only add additional entries where the topic changes significantly.\n"
            "- Each label should be 4-10 words summarizing that segment's main theme.\n"
            "- Return ONLY the JSON array, nothing else."
        )

        print(f"\n[Agent_0_v2] Running LLM boundary detection on {len(self.chunk_buffer)} chunks "
              f"({self.total_buffer_chars} chars)...", flush=True)

        try:
            response = self.llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ])
        except Exception as e:
            print(f"[Agent_0_v2] ⚠️ LLM call failed: {e} — keeping buffer for next attempt", flush=True)
            return None

        boundaries = self._parse_llm_boundaries(response.content)
        segments = self._create_segments_from_boundaries(boundaries, is_final)

        # Write all completed segments to Excel
        for seg in segments:
            write_to_excel(seg, self.excel_output_path)
            print(f"\n[Agent_0_v2] Segment Boundary: {seg['segment_label']}  "
                  f"[{seg['start_time']:.0f}s - {seg['end_time']:.0f}s]\n", flush=True)

        if not segments:
            return None

        # Return first segment now; queue the rest
        first = segments[0]
        self.pending_segments.extend(segments[1:])
        return first

    def _parse_llm_boundaries(self, response_text):
        """
        Extract the JSON array of boundaries from the LLM response.

        Expected format:
            [{"timestamp": 0, "label": "Introduction to Linear Regression"}, ...]

        Handles markdown code fences and extra surrounding text gracefully.
        """
        text = response_text.strip()

        # Strip markdown code fences if present
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

        # Try to extract a JSON array from the response
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            try:
                arr = json.loads(match.group())
                if isinstance(arr, list):
                    # Validate entries
                    valid = []
                    for entry in arr:
                        if isinstance(entry, dict) and "timestamp" in entry and "label" in entry:
                            valid.append({
                                "timestamp": float(entry["timestamp"]),
                                "label": str(entry["label"]).strip(),
                            })
                    if valid:
                        return valid
            except (json.JSONDecodeError, ValueError):
                pass

        # Fallback: treat entire buffer as one segment
        print("[Agent_0_v2] ⚠️  Could not parse LLM boundaries — treating buffer as single segment", flush=True)
        if self.chunk_buffer:
            return [{
                "timestamp": self.chunk_buffer[0]["start"],
                "label": self._fallback_label(),
            }]
        return []

    def _fallback_label(self):
        """Generate a label for the entire buffer when JSON parsing fails."""
        full_text = " ".join(c["text"] for c in self.chunk_buffer)
        prompt = (
            "Generate a short, meaningful label (4-10 words) that summarizes "
            "the main theme of this lecture transcript segment:\n\n" + full_text[:3000]
        )
        response = self.llm.invoke([
            SystemMessage(content="You are a thematic segmentation assistant."),
            HumanMessage(content=prompt),
        ])
        return response.content.strip()

    def _create_segments_from_boundaries(self, boundaries, is_final):
        """
        Split the chunk buffer into segments based on boundary timestamps.

        Each boundary marks the start of a new topic.  The segment between
        boundary[i] and boundary[i+1] gets boundary[i]'s label.

        If ``is_final`` is False, chunks after the LAST boundary stay in the
        buffer (they might belong to a segment that continues in the next
        batch).  If ``is_final`` is True, everything is emitted.
        """
        if not boundaries:
            return []

        # Sort boundaries by timestamp
        boundaries.sort(key=lambda b: b["timestamp"])

        # Build boundary intervals: each boundary owns [b_start, b_end)
        # For the last boundary b_end is inf (final) or "keep for next round".
        intervals = []  # (b_start, b_end, label, is_last)
        for idx in range(len(boundaries)):
            b_start = boundaries[idx]["timestamp"]
            label = boundaries[idx]["label"]
            if idx + 1 < len(boundaries):
                b_end = boundaries[idx + 1]["timestamp"]
                intervals.append((b_start, b_end, label, False))
            else:
                intervals.append((b_start, float("inf"), label, True))

        # Assign each chunk to the interval whose start is closest without
        # exceeding the chunk's midpoint.  This avoids the strict >= problem
        # when the LLM rounds timestamps to whole seconds.
        interval_chunks = [[] for _ in intervals]
        for c in self.chunk_buffer:
            c_mid = (c["start"] + c["end"]) / 2.0
            best = 0
            for i, (b_start, b_end, _, _) in enumerate(intervals):
                if b_start <= c_mid:
                    best = i
            interval_chunks[best].append(c)

        segments = []
        last_emitted_idx = -1

        for i, (b_start, b_end, label, is_last) in enumerate(intervals):
            if is_last and not is_final:
                # Keep these chunks for the next round
                remaining = interval_chunks[i]
                self.chunk_buffer = remaining
                self.total_buffer_chars = sum(len(c["text"]) for c in remaining)
                break

            seg_chunks = interval_chunks[i]
            if not seg_chunks:
                continue

            segment_text = " ".join(c["text"] for c in seg_chunks)
            segments.append({
                "segment_label": label,
                "segment_text": segment_text,
                "start_time": seg_chunks[0]["start"],
                "end_time": seg_chunks[-1]["end"],
                "segment_id": str(uuid.uuid4()),
            })
            last_emitted_idx = i

        # Clear buffer if everything was emitted
        if is_final:
            self.chunk_buffer = []
            self.total_buffer_chars = 0
        elif last_emitted_idx >= 0 and not intervals[-1][3]:
            # All intervals emitted (no trailing "keep" interval)
            self.chunk_buffer = []
            self.total_buffer_chars = 0

        return segments


# ── Standalone Excel helpers (same as Agent_0.py) ────────────────────

def create_new_excel(excel_path="agent_outputs.xlsx"):
    """Create a new Excel file with headers, overwriting if exists"""
    wb = Workbook()
    ws = wb.active
    ws.title = "Agent Segments"
    
    headers = ["Predicted Theme", "Start Time (s)", "End Time (s)", "Segment Text"]
    ws.append(headers)
    
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal='center')
    
    ws.column_dimensions['A'].width = 30
    ws.column_dimensions['B'].width = 15
    ws.column_dimensions['C'].width = 15
    ws.column_dimensions['D'].width = 80
    
    wb.save(excel_path)
    print(f"📊 New Excel file created: {excel_path}")


def get_excel_stats(excel_path="agent_outputs.xlsx"):
    """Get statistics about the Excel output file"""
    if not os.path.exists(excel_path):
        return {"exists": False, "total_segments": 0}
    
    try:
        wb = load_workbook(excel_path)
        ws = wb.active
        total_segments = ws.max_row - 1 if ws.max_row > 1 else 0
        return {
            "exists": True,
            "total_segments": total_segments,
            "file_path": excel_path,
        }
    except Exception as e:
        return {"exists": False, "error": str(e), "total_segments": 0}


# ── Testing ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing Agent_0_v2 (LLama3-based boundary detection):")
    print("=" * 60)
    
    create_new_excel()
    
    segmenter = ThematicSegmenter(max_context_chars=500)  # low threshold for testing
    
    test_chunks = [
        ("Today we will discuss linear regression which is a fundamental supervised learning algorithm.", 0, 5),
        ("Linear regression helps us predict continuous values by finding the best line through data points.", 5, 10),
        ("The cost function in linear regression measures how far our predictions are from actual values.", 10, 15),
        ("Now let's move to neural networks. Neural networks are inspired by biological neurons in the brain.", 15, 20),
        ("A neural network consists of layers of interconnected nodes that process information.", 20, 25),
        ("Each neuron receives inputs, applies weights, and passes the result through an activation function.", 25, 30),
        ("Deep learning uses neural networks with many layers to learn complex patterns.", 30, 35),
        ("Backpropagation is the algorithm used to train neural networks by adjusting weights.", 35, 40),
    ]
    
    all_segments = []
    
    for i, (chunk, start_time, end_time) in enumerate(test_chunks, 1):
        print(f"\nProcessing chunk {i}: {chunk[:50]}...")
        print(f"Time: {start_time}s - {end_time}s")
        
        info = segmenter.get_current_segment_info()
        print(f"Buffer: {info['num_chunks']} chunks, {info['current_length']} chars")
        
        result = segmenter.process_chunk(chunk, start_time, end_time)
        if result:
            print(f"✅ Segment: {result['segment_label']}  [{result['start_time']:.0f}s-{result['end_time']:.0f}s]")
            all_segments.append(result)
            
            # Drain pending segments
            while True:
                pending = segmenter.process_chunk("", None, None)
                if not pending:
                    break
                print(f"✅ Pending: {pending['segment_label']}  [{pending['start_time']:.0f}s-{pending['end_time']:.0f}s]")
                all_segments.append(pending)
    
    # Flush remaining
    print("\nFlushing remaining buffer...")
    remaining = segmenter.flush_remaining()
    for seg in remaining:
        print(f"✅ Final: {seg['segment_label']}  [{seg['start_time']:.0f}s-{seg['end_time']:.0f}s]")
        all_segments.append(seg)
    
    # Stats
    stats = get_excel_stats()
    print(f"\n📈 Total segments: {len(all_segments)}")
    print(f"📊 Excel rows: {stats['total_segments']}")
    print("Testing completed! Check agent_outputs.xlsx for results.")
