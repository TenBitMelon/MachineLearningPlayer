package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.RecordComponent;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.*;

public class TrainingLogger implements AutoCloseable {
    private final BufferedWriter writer;
    private final Set<String> loggedColumns = new HashSet<>();

    public TrainingLogger(ExperimentConfig args) {
        String logDir = "training/" + args.experimentId;

        try {
            Files.createDirectories(Paths.get(logDir));
        } catch (IOException e) {
            throw new RuntimeException(e);
        }

        try {
            String filePath = logDir + "/log.csv";
            this.writer = new BufferedWriter(new FileWriter(filePath, false));

            writer.write("");
            writer.flush();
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

    public void close() {
        try {
            if (writer != null)
                writer.close();
        } catch (IOException e) {
            System.err.println("Failed to close the writer");
        }
    }
}

