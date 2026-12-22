# Training server agent

The Java agent for **Paper 1.21.5-101 / a033e3b**.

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
java -javaagent:agents/mlp-server-agent.jar=recipes,advancements,shape-warmup -jar paper-1.21.5-101.jar
```

## Independent switches

| Switch               | Exact scope                                                                                                                              |
|----------------------|------------------------------------------------------------------------------------------------------------------------------------------|
| `recipes`            | Skip recipe JSON decoding. Crafting/smelting recipe data is absent.                                                                      |
| `advancements`       | Override the preparation stage with an empty map                                                                                         |
| `functions`          | Skip datapack function reload and per-tick execution.                                                                                    |
| `shape-warmup`       | Skip `BlockStateBase.initCaches(VoxelShape, boolean)`                                                                                    |
| `weather`            | Skip weather advancement and rain;                                                                                                       |
| `spawning`           | Skip natural chunk spawning, custom world spawners, and vanilla mob-spawner block ticks                                                  |
| `redstone`           | Suppress redstone power updates/neighbor handling, repeater/comparator ticks, observer ticks, and redstone-torch ticks/neighbor handling |
| `random-ticks`       | Skip Paper's optimized random block/fluid tick loop                                                                                      |
| `fire`               | Skip fire ticks.                                                                                                                         |
| `map-colors`         | Skip map-color cache.                                                                                                                    |
| `lazy-diagnostics`   | Skip the dummy crash-report preload                                                                                                      |
| `lazy-datafixer`     | Disable schema validation/optimization and defer the real migration engine                                                               |
| `no-legacy-mappings` | Avoid the legacy mapping cache                                                                                                           |
| `lighting`           | Skip light/occlusion cache calculations, lighting update queues and propagation                                                          |
| `support-cache`      | Compute face-support queries on demand                                                                                                   |
| `block-updates`      | Suppress scheduled block callbacks, block events, block entity ticks, neighbor notifications and shape propagation                       |
| `fluids`             | Removes scheduled fluid ticks                                                                                                            |
| `player-move-events` | In `handleMovePlayer`, use `!(player instanceof Agent) || ((delta > 1f / 256 || deltaAngle > 10f) && !player.isImmobile())` for the move-event gate |

`player-move-events` bypasses the move-event threshold and immobility check for
ordinary players. `Agent` instances and subclasses retain the original gate.
The agent checks the class hierarchy by name through a cached bootstrap hook so
NMS does not need to resolve the plugin's class loader. Event handling, including
cancellation and teleport behavior, remains in the original method.

`src/agent/test/com/tenbitmelon/mlpagent/MovementEventPatchCheck.java` extracts the
patched gate from the pinned Paper class and executes 150 cases covering strict
thresholds, NaN, immobility, normal players, and plugin-loaded Agent subclasses.
Run it with the agent flag enabled and `-Xverify:all` to verify the complete
transformed listener as well. It requires the agent JAR, ASM 9.8, and Paper's
runtime libraries on the test class path, plus the mapped Paper JAR as its first
argument. It bootstraps registries without starting a server.
