import time
import queue
import concurrent.futures
import importlib.util
import sys
import os
import threading

# Load VideoTranscriber from local file `whisper_live_final_copy.py` (robust path)
here = os.path.dirname(os.path.abspath(__file__))
spec_path = os.path.join(here, "whisper_live_final_copy.py")
spec = importlib.util.spec_from_file_location("whisper_live_final_copy", spec_path)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load module spec for whisper_live_final_copy from {spec_path}")
whisper_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(whisper_module)
VideoTranscriber = whisper_module.VideoTranscriber

from Agent_1 import extract_topics_from_text
from agent_2 import recommend_for_topics
from agent_0_v2 import ThematicSegmenter, update_excel_row
from judge_agent import BoundaryJudge

THRESH = 200  # still controls how frequently new partial chunks go into Agent_0

def run(subject, video_path):
    if not subject:
        raise ValueError("subject must be provided to run()")
    if not video_path:
        raise ValueError("video_path must be provided to run()")
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    t = VideoTranscriber(video_path=video_path, model_name="tiny", buffer_seconds=4.5, show_video=False)
    # Create segmenter with timestamped Excel output
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    excel_filename = f"{video_name}_{time.strftime('%Y%m%d_%H%M%S')}.xlsx"
    segmenter = ThematicSegmenter(excel_output_path=excel_filename)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=6)
    pending_futures = set()
    _futures_lock = threading.Lock()
    chunk_counter = 0
    
    # Track timing for segments
    current_start_time = None
    last_msg_end_time = 0  # Track last video timestamp for final flush

    def _drain_futures(timeout=120):
        """Wait for in-flight Agent_1/2 futures to finish (with timeout)."""
        with _futures_lock:
            snapshot = set(pending_futures)
        if not snapshot:
            return
        done, not_done = concurrent.futures.wait(
            snapshot, timeout=timeout,
            return_when=concurrent.futures.ALL_COMPLETED,
        )
        for fut in done:
            try:
                fut.result()
            except Exception as e:
                print(f"Pipeline error: {e}", flush=True)
        with _futures_lock:
            pending_futures.difference_update(done)
        if not_done:
            print(f"[drain] {len(not_done)} futures still running after {timeout}s timeout", flush=True)

    def _remove_future(fut):
        """Done-callback: auto-remove completed futures from pending set."""
        with _futures_lock:
            pending_futures.discard(fut)
        try:
            fut.result()
        except Exception as e:
            print(f"Pipeline error (background): {e}", flush=True)

    def _reprocess_segment(segment_id, seg_data):
        """Callback invoked by the judge to re-trigger Agent_1 -> Agent_2
        for segments whose text changed after a merge."""
        text = seg_data["segment_text"]
        label = seg_data["segment_label"]
        sid = seg_data.get("segment_id", segment_id)
        print(f"-> [judge-reprocess {sid[:8]}] {label}", flush=True)

        def _run_pipeline():
            topics = extract_topics_from_text(subject, text)
            print(f"-> [judge-reprocess {sid[:8]}] Agent_1 topics:", topics, flush=True)
            update_excel_row(excel_filename, sid, agent1_topics=topics)
            recs = recommend_for_topics(subject, topics)
            print(f"-> [judge-reprocess {sid[:8]}] Agent_2 recs done", flush=True)
            update_excel_row(excel_filename, sid, agent2_resources=recs)

        fut = executor.submit(_run_pipeline)
        with _futures_lock:
            pending_futures.add(fut)
        fut.add_done_callback(lambda f: _remove_future(f))

    judge = BoundaryJudge(
        excel_path=excel_filename,
        review_every=5,
        reprocess_callback=_reprocess_segment,
    )
    # Let the judge drain in-flight futures before reading Excel
    judge.wait_for_pending = _drain_futures

    def process_segment(seg_data, cid):
        """Send completed segment to Agent_1 and then Agent_2."""
        label = seg_data["segment_label"]
        text = seg_data["segment_text"]
        sid = seg_data["segment_id"]
        print(f"-> [segment {cid}] Thematic Label: {label}", flush=True)
        print(f"-> [segment {cid}] Submitting Agent_1 → Agent_2 pipeline...", flush=True)

        def _run_pipeline():
            """Run Agent_1 then Agent_2 sequentially so a single future
            covers all Excel writes for this segment."""
            topics = extract_topics_from_text(subject, text)
            print(f"-> [segment {cid}] Agent_1 extracted topics:", topics, flush=True)
            update_excel_row(excel_filename, sid, agent1_topics=topics)

            print(f"-> [segment {cid}] Submitting Agent_2 (resource recommendations)...", flush=True)
            recs = recommend_for_topics(subject, topics)
            print(f"-> [segment {cid}] Agent_2 recommendations (JSON):", flush=True)
            print(recs, flush=True)
            update_excel_row(excel_filename, sid, agent2_resources=recs)

        fut = executor.submit(_run_pipeline)
        with _futures_lock:
            pending_futures.add(fut)
        fut.add_done_callback(lambda f: _remove_future(f))

        # Notify the judge so it can trigger periodic boundary review
        judge.notify_segment_added()

    if not t.start():
        raise RuntimeError("Failed to start video transcriber")
    accum = ""
    try:
        done = False
        while not done:
            try:
                msg = t.out_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if msg.get("type") == "transcript":
                text = msg.get("text", "").strip()
                if not text:
                    continue

                # Capture timing information
                msg_start_time = msg.get('start', 0)
                msg_end_time = msg.get('end', 0)
                
                # Set start time for new accumulation
                if current_start_time is None:
                    current_start_time = msg_start_time
                last_msg_end_time = msg_end_time

                accum = (accum + " " + text) if accum else text
                print(f"[{msg_start_time:.0f}-{msg_end_time:.0f}s] {text[:200].replace(chr(10), ' ')}", flush=True)

                if len(accum) >= THRESH:
                    # Pass timing information to the segmenter
                    seg_data = segmenter.process_chunk(accum, current_start_time, msg_end_time)
                    accum = ""
                    current_start_time = None  # Reset for next accumulation
                    if seg_data:
                        chunk_counter += 1
                        process_segment(seg_data, chunk_counter)
                        # Drain any additional segments from the same LLM call
                        while True:
                            pending = segmenter.process_chunk("", None, None)
                            if not pending:
                                break
                            chunk_counter += 1
                            process_segment(pending, chunk_counter)

            elif msg.get("type") == "done":
                done = True

        # Final flush — push any remaining accumulated text into the buffer
        if accum.strip():
            seg_data = segmenter.process_chunk(accum, current_start_time or 0, last_msg_end_time)
            if seg_data:
                chunk_counter += 1
                process_segment(seg_data, chunk_counter)
                while True:
                    pending = segmenter.process_chunk("", None, None)
                    if not pending:
                        break
                    chunk_counter += 1
                    process_segment(pending, chunk_counter)

        # Flush all remaining buffered chunks through the LLM
        remaining_segments = segmenter.flush_remaining()
        for seg_data in remaining_segments:
            chunk_counter += 1
            process_segment(seg_data, chunk_counter)

        # Wait for all in-flight Agent_1/2 work to finish
        _drain_futures()

        # Final judge review (may retrigger Agent_1/2 for merged rows)
        judge.run_final_review()

        # Wait for any reprocess futures spawned by the final review
        _drain_futures()

        print(f"\n📊 Segmentation completed! Results saved to: {excel_filename}")
        
        # Print summary statistics
        from agent_0_v2 import get_excel_stats
        stats = get_excel_stats(excel_filename)
        if stats['exists']:
            print(f"📈 Total segments created: {stats['total_segments']}")
        else:
            print("⚠️  No segments were created")
    finally:
        t.stop()
        executor.shutdown(wait=True)
        print("Orchestration finished.", flush=True)

if __name__ == "__main__":
    subject = None
    video_path = None
    
    # Check if arguments were provided as command line arguments
    if len(sys.argv) > 2:
        video_path = sys.argv[1]
        subject = sys.argv[2]
        print(f"Using video: {video_path}")
        print(f"Using subject: {subject}")
    elif len(sys.argv) > 1:
        video_path = sys.argv[1]
        print(f"Using video: {video_path}")
    
    # If no video path provided, ask for it
    if not video_path:
        try:
            video_path = input("Enter the path to the video file: ").strip()
            if not video_path:
                print("Error: Video path is required")
                sys.exit(1)
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            sys.exit(0)
    
    # Verify video file exists
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)
    
    # Check if subject was provided
    if not subject:
        if os.environ.get("SUBJECT"):
            subject = os.environ.get("SUBJECT")
            print(f"Using subject from environment: {subject}")
        else:
            try:
                subject = input("Enter the subject of the lecture: ").strip()
                if not subject:
                    subject = "Unknown Subject"
            except (EOFError, KeyboardInterrupt):
                print("\nExiting...")
                sys.exit(0)
    
    print(f"\n🎓 Subject: {subject}")
    print(f"🎬 Video: {video_path}")
    print("📹 Starting video transcription...")
    print("💡 Press Ctrl+C to stop.\n")
    
    try:
        run(subject, video_path)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        print("Exited cleanly.")
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)
