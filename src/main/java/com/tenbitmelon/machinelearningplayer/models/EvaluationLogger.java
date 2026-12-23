package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import com.tenbitmelon.machinelearningplayer.environment.StepResult;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.StringJoiner;

public final class EvaluationLogger implements AutoCloseable {
    private final Competitor model;
    private final Competitor opponent;
    private final String matchId;
    private final Csv episodes;
    private final Csv summaries;
    private final LoggedStatistics totals = new LoggedStatistics();
    private int games, wins, losses, draws, timeouts, steps;
    private double returns;

    public EvaluationLogger(Path evaluationDirectory, String matchId, String side, Competitor model, Competitor opponent, int limit) throws IOException {
        this(evaluationDirectory, matchId, side, model, opponent, limit, null);
    }

    public EvaluationLogger(Path evaluationDirectory, String matchId, String side, Competitor model, Competitor opponent, int limit, ExperimentConfig config) throws IOException {
        this.model = model;
        this.opponent = opponent;
        this.matchId = matchId;

        Path directory = evaluationDirectory.resolve(matchId).resolve(side);
        Files.createDirectories(directory);

        episodes = new Csv(directory.resolve("episodes.csv"));

        try {
            summaries = new Csv(directory.resolve("summary.csv"));
        } catch (IOException e) {
            episodes.close();
            throw e;
        }
    }

    private static void metrics(Map<String, Object> row, LoggedStatistics s) {
        s.logWeapons(row);
        row.put("damage_dealt", s.damageDealt());
        row.put("damage_taken", s.damageTaken());
        row.put("damage_blocked", s.damageBlocked());
        row.put("arrows_fired", s.arrowsFired());
        row.put("arrows_hit", s.arrowsHit());
        row.put("arrow_accuracy", s.arrowsFired() == 0 ? null : s.arrowsHit() / s.arrowsFired());
        row.put("bow_selected_steps", s.bowSelectedSteps());
        row.put("bow_drawing_steps", s.bowDrawingSteps());
        row.put("bow_fully_drawn_steps", s.bowFullyDrawnSteps());
        row.put("shield_using_steps", s.shieldUsingSteps());
        row.put("avg_distance", s.avgDistanceBetween());
        row.put("avg_hp_difference", s.avgHpDiffOnTerminate());
    }

    private Map<String, Object> identity() {
        Map<String, Object> row = new LinkedHashMap<>();
        row.put("match_id", matchId);
        row.put("model_alias", model.alias());
        row.put("experiment_id", model.experiment());
        row.put("checkpoint", model.checkpoint());
        row.put("opponent_alias", opponent.alias());
        row.put("opponent_experiment_id", opponent.experiment());
        row.put("opponent_checkpoint", opponent.checkpoint());

        return row;
    }

    public void episode(double reward, int length, LoggedStatistics stats, StepResult.Outcome outcome, float health, float opponentHealth) throws IOException {
        games++;

        if (outcome == null) timeouts++;
        else switch (outcome) {
            case WIN -> wins++;
            case LOSS -> losses++;
            case DRAW -> draws++;
        }

        steps += length;
        returns += reward;

        totals.add(stats);

        Map<String, Object> row = identity();
        row.put("episode", games);
        row.put("outcome", outcome == null ? "TIMEOUT" : outcome);
        row.put("return", reward);
        row.put("length", length);
        row.put("health", health);
        row.put("opponent_health", opponentHealth);

        metrics(row, stats);
        episodes.write(row);

        row = identity();
        row.put("games", games);
        row.put("wins", wins);
        row.put("losses", losses);
        row.put("draws", draws);
        row.put("timeouts", timeouts);
        row.put("win_rate", (double) wins / games);
        row.put("loss_rate", (double) losses / games);
        row.put("draw_rate", (double) draws / games);
        row.put("timeout_rate", (double) timeouts / games);
        int decided = wins + losses + draws;
        row.put("match_score", decided == 0 ? null : (wins + 0.5 * draws) / decided);
        row.put("avg_return", returns / games);
        row.put("avg_length", (double) steps / games);
        row.put("steps", steps);

        metrics(row, totals);
        summaries.write(row);
    }

    public String summary() {
        return model.alias() + " vs " + opponent.alias() + ": " + statistics();
    }

    String opponentAlias() {
        return opponent.alias();
    }

    String statistics() {
        return "W/L/D/T=" + wins + "/" + losses + "/" + draws + "/" + timeouts
            + ", games=" + games + ", winRate=" + (games == 0 ? 0 : (double) wins / games);
    }

    @Override
    public void close() throws IOException {
        try {
            episodes.close();
        } finally {
            summaries.close();
        }
    }

    public record Competitor(String alias, String experiment, int checkpoint) {}

    private static final class Csv implements AutoCloseable {
        private final BufferedWriter writer;
        private List<String> columns;

        Csv(Path path) throws IOException {
            writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW);
        }

        void write(Map<String, Object> data) throws IOException {
            Map<String, Object> row = new LinkedHashMap<>();
            row.put("timestamp", LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss")));
            row.putAll(data);
            if (columns == null) {
                columns = List.copyOf(row.keySet());
                writer.write(String.join(",", columns));
                writer.newLine();
            }
            StringJoiner values = new StringJoiner(",");
            for (String column : columns) {
                Object value = row.get(column);
                values.add(value == null ? "" : "\"" + value.toString().replace("\"", "\"\"") + "\"");
            }
            writer.write(values.toString());
            writer.newLine();
            writer.flush();
        }

        @Override
        public void close() throws IOException {writer.close();}
    }
}
