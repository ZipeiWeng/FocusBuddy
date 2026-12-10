"""Score the two audible test policies against confirmed activity episodes."""

from statistics import median

from .focus_decision import UNRELATED
from .sensing_alignment import _time


def score_test_cues(episodes, *, sustained_seconds=15):
    if sustained_seconds <= 0:
        raise ValueError('sustained duration must be positive')
    counters = {cue: {'played_on_distraction': 0, 'played_on_other_activity': 0, 'eligible_episodes': 0,
                      'detected_episodes': 0, 'first_cue_seconds': []}
                for cue in ('single_window', 'sustained')}
    occupied = set()
    for episode in episodes:
        if episode.get('confirmed_by') != 'user' or episode.get('label') not in (
                'work_related', UNRELATED, 'break_or_away'):
            raise ValueError('test cues require independently confirmed labels')
        rows = episode.get('decisions', [])
        if not rows or any('test_sound_events' not in row for row in rows):
            raise ValueError('select only windows from a two-cue test run')
        start = _time(rows[0]['window_start_utc'])
        previous = start
        when = {key: [] for key in counters}
        for row in rows:
            first, last = _time(row['window_start_utc']), _time(row['window_end_utc'])
            key = (episode['session_id'], first, last)
            if first != previous or first >= last or key in occupied:
                raise ValueError('use contiguous, non-overlapping confirmed test episodes')
            occupied.add(key)
            previous = last
            for event in row['test_sound_events']:
                if (event['kind'] in when and event['status'] == 'played' and
                        event.get('reason', 'task_unrelated') == 'task_unrelated'):
                    when[event['kind']].append(_time(event['attempt_utc']))
        distracted = episode['label'] == UNRELATED
        duration = (previous - start).total_seconds()
        for cue, score in counters.items():
            score['played_on_distraction' if distracted else 'played_on_other_activity'] += len(when[cue])
            if distracted and (cue == 'single_window' or duration >= sustained_seconds):
                score['eligible_episodes'] += 1
                if when[cue]:
                    score['detected_episodes'] += 1
                    score['first_cue_seconds'].append(round((min(when[cue]) - start).total_seconds(), 3))
    for score in counters.values():
        played = score['played_on_distraction'] + score['played_on_other_activity']
        score['missed_episodes'] = score['eligible_episodes'] - score['detected_episodes']
        score['precision'] = score['played_on_distraction'] / played if played else None
        eligible = score['eligible_episodes']
        score['episode_recall'] = score['detected_episodes'] / eligible if eligible else None
        times = score['first_cue_seconds']
        score['median_seconds_from_labeled_window_start'] = median(times) if times else None
    return {'labeled_windows': len(occupied), 'sustained_minimum_labeled_seconds': sustained_seconds, 'cues': counters}
