package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.LinkedHashSet;
import java.nio.file.Path;
import java.util.Map;
import java.util.Set;
import java.util.StringJoiner;

public class TrainingLogger implements AutoCloseable {
    private final BufferedWriter writer;
    private final BufferedWriter historicalWriter;
    private final Set<String> loggedColumns = new LinkedHashSet<>();

    public TrainingLogger(ExperimentConfig args) {
        Path directory = Path.of("training", args.experimentId);

        try {
            Files.createDirectories(directory);
        } catch (IOException e) {
            throw new RuntimeException(e);
        }

        try {
            Path filePath = directory.resolve("log.csv");
            this.writer = new BufferedWriter(new FileWriter(filePath.toFile(), false));

            writer.write("");
            writer.flush();

            Path historicalPath = directory.resolve("historical_matches.csv");
            historicalWriter = new BufferedWriter(new FileWriter(historicalPath.toFile(), false));
            historicalWriter.write("timestamp,learner_iteration,opponent_iteration,wins,losses,draws,truncations,games,match_score");
            historicalWriter.newLine();
            historicalWriter.flush();
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }

    public void writeHeader(Map<String, Object> trainingData) {
        if (!loggedColumns.isEmpty() || trainingData.isEmpty()) return;
        loggedColumns.addAll(trainingData.keySet());

        StringJoiner header = new StringJoiner(",");
        header.add("timestamp");
        for (String entry : trainingData.keySet()) {
            header.add(entry);
        }

        try {
            writer.write(header.toString());
            writer.newLine();
            writer.flush();
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }

    public void logStep(Map<String, Object> trainingStep) throws IOException {
        writeHeader(trainingStep);

        StringJoiner row = new StringJoiner(",");

        String timestamp = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss"));
        row.add(timestamp);

        for (String column : loggedColumns) {
            Object value = trainingStep.get(column);
            row.add(value != null ? value.toString() : "");
        }

        writer.write(row.toString());
        writer.newLine();
        writer.flush();
    }

    void logHistoricalMatches(int learnerIteration, long opponentIteration, HistoricalMatchStats stats) throws IOException {
        historicalWriter.write(LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss"))
            + "," + learnerIteration + "," + opponentIteration + "," + stats.wins + "," + stats.losses
            + "," + stats.draws + "," + stats.truncations + "," + stats.games() + "," + stats.matchScore());
        historicalWriter.newLine();
        historicalWriter.flush();
    }

    public void close() {
        try {
            historicalWriter.close();
        } catch (IOException e) {
            System.err.println("Failed to close historical match writer: " + e.getMessage());
        }
        try {
            if (writer != null)
                writer.close();
        } catch (IOException e) {
            System.err.println("Failed to close the writer");
        }
    }
}

