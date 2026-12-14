package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.environment.StepResult;

final class HistoricalMatchStats {
    int wins;
    int losses;
    int draws;
    int truncations;

    void record(StepResult.Outcome firstPlayerOutcome, boolean historicalIsFirstPlayer) {
        if (firstPlayerOutcome == null) truncations++;
        else if (firstPlayerOutcome == StepResult.Outcome.DRAW) draws++;
        else if ((firstPlayerOutcome == StepResult.Outcome.WIN) != historicalIsFirstPlayer) wins++;
        else losses++;
    }

    int games() {return wins + losses + draws + truncations;}

    String matchScore() {
        int resolved = wins + losses + draws;
        return resolved == 0 ? "" : Double.toString((wins + 0.5 * draws) / resolved);
    }
}
