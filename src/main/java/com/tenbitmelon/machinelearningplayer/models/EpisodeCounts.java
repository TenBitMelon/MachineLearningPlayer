package com.tenbitmelon.machinelearningplayer.models;

import java.util.Map;

final class EpisodeCounts {
    private int selfEnds, selfTimeouts, historicalEnds, historicalTimeouts;

    void record(boolean historical, boolean terminated) {
        if (historical) {
            if (terminated) historicalEnds++;
            else historicalTimeouts++;
        } else {
            if (terminated) selfEnds++;
            else selfTimeouts++;
        }
    }

    void reset() {
        selfEnds = selfTimeouts = historicalEnds = historicalTimeouts = 0;
    }

    void log(Map<String, Object> row) {
        row.put("num_terminations", selfEnds + historicalEnds);
        row.put("num_truncations", selfTimeouts + historicalTimeouts);
        row.put("self_play_terminations", selfEnds);
        row.put("self_play_truncations", selfTimeouts);
        row.put("historical_terminations", historicalEnds);
        row.put("historical_truncations", historicalTimeouts);
    }
}
