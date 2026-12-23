# Training server agent

The Java agent for **Paper 26.4.1-83 / 54df8c5**, running on Java 25.

## Build and use

Run from the repository root.

```powershell
.\gradlew.bat agentJar
.\gradlew.bat copyAgentToServer
```

- Gradle `assemble` will build both JARs.
- `copyAgentToServer` installs `build/libs/mlp-server-agent.jar` under `agents/`.
- `copyAllToServer` also installs the plugin and its dependencies.

```text
java -javaagent:agents/mlp-server-agent.jar=recipes,advancements,shape-warmup -jar paper-26.4.1-83.jar
```

## Independent switches

| Switch               | Exact scope                                                                                                                              |
|----------------------|------------------------------------------------------------------------------------------------------------------------------------------|
| `recipes`            | Skip recipe registry JSON and tag loading                                                                                                |
| `advancements`       | Skip advancement registry JSON and tag loading                                                                                           |
| `functions`          | Skip datapack function reload and per-tick execution.                                                                                    |
| `shape-warmup`       | Skip `BlockStateBase.initCaches(VoxelShape, boolean)`                                                                                    |
| `weather`            | Skip weather advancement and rain;                                                                                                       |
| `spawning`           | Skip natural chunk spawning, custom world spawners, and vanilla mob-spawner block ticks                                                  |
| `redstone`           | Suppress redstone power updates/neighbor handling, repeater/comparator ticks, observer ticks, and redstone-torch ticks/neighbor handling |
| `random-ticks`       | Skip Paper's optimized random block/fluid tick loop                                                                                      |
| `fire`               | Skip fire ticks.                                                                                                                         |
| `map-colors`         | Skip map-color cache.                                                                                                                    |
| `lazy-diagnostics`   | Skip the dummy crash-report preload                                                                                                      |
| `lazy-datafixer`     | Disable schema validation/optimization; defer data/file migration engines until actual migration/schema/file-fixer access.               |
| `no-legacy-mappings` | Compatibility no-op: Paper 26.4.1 no longer has the legacy mapping class. Logs that no patch is needed.                                  |
| `lighting`           | Skip light/occlusion cache calculations, lighting update queues and propagation                                                          |
| `support-cache`      | Compute face-support queries on demand                                                                                                   |
| `block-updates`      | Suppress scheduled block callbacks, block events, block entity ticks, neighbor notifications and shape propagation                       |
| `fluids`             | Removes scheduled fluid ticks                                                                                                            |
| `player-move-events` | In `handlePlayerPositionChange`, use `!(player instanceof Agent)                                                                         || ((delta > 1d / 256 || deltaAngle > 10f) && !player.isImmobile())` for the move-event gate |
