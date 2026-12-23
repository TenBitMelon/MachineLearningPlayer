# Machine Learning Player (Java + LibTorch)

A native Java implementation of Proximal Policy Optimization (PPO) running directly inside a
Minecraft Paper server.

![Status](https://img.shields.io/badge/Status-Experimental%20%2F%20WIP-red)
![Java](https://img.shields.io/badge/Java-21-orange)
![PyTorch](https://img.shields.io/badge/LibTorch-C%2B%2B-firebrick)
![Platform](https://img.shields.io/badge/Platform-Windows%20(x86__64)-blue)


> **🚧 Please read before using or building 🚧**
>
> This project is functional! That doesn't mean its bug free.
> * The build setup uses specific LibTorch/JavaCPP dependencies and is currently hardcoded for **Windows (x86_64) with
    CUDA**.
> * I have only tested it on my computer, I don't know if it works anywhere else.

## Overview

This project attempts to port the logic from [CleanRL's PPO implementation](https://docs.cleanrl.dev/rl-algorithms/ppo/)
entirely into Java, running as a Spigot/Paper plugin.

Instead of bridging to Python (like MineRL), this project uses **JavaCPP** to access **LibTorch (PyTorch C++)** directly
from Java. This allows the Network training loop to run synchronously with the Minecraft
Server tick loop, sharing memory and data without network overhead.

### Things

* **In-Engine Training:** No external Python scripts. The server *is* the training environment.
* **Vectorized Environments:** Simulates multiple "Agents" ($N$ environments) on a single server thread, batched into
  single Tensor operations.
* **PPO + LSTM:** Implements Proximal Policy Optimization with Recurrent Neural Networks (LSTM) to handle partial
  observability.
* **Visual Debugger:** A custom, in-game 3D UI using `TextDisplay` entities to visualize tensors, probabilities, and
  logs in real-time.
* **Mixed Action Space:** Agents output discrete movement keys (WASD) and continuous rotation (Yaw/Pitch)
  simultaneously.

## Running & Building

To run or build this, you need a specific environment:

1. **OS:** Windows 10 (idk about 11) (Current build scripts are hardcoded for `windows-x86_64`)
2. **Java:** JDK 25
3. **GPU:** NVIDIA GPU, CUDA support is required
4. **Minecraft:** Paper 26.4.1

## Building and running

The build uses released JavaCPP/PyTorch bindings and the Windows CUDA runtime
redistribution JARs. This means an NVIDIA GPU and compatible driver are required.

```bash
./gradlew.bat copyAllToServer
```

`copyAllToServer` installs the plugin, dependency JARs, and optimizer agent.
When developing, use `copyJarToServer` to just rebuild the Jar.

The server folder should look like this:

```text
server-folder/
  run.bat
  paper-26.4.1-83.jar
  agents/mlp-server-agent.jar
  plugins/MachineLearningPlayer-1.0.0-SNAPSHOT.jar
  plugins/lib/*.jar
```

The destination defaults to the project's `run/` folder. You likely want to override it with the `MLP_SERVER_DIR`
environment variable.
Relative destinations resolve from the project directory.

## Running the Project

1. **Server Configuration:**

   Save this as `run.bat` beside the Paper JAR. It requires Java 25 on `PATH` and the plugin dependencies described
   above.

   ```bat
   @echo off
   cd /d "%~dp0"
   java --enable-native-access=ALL-UNNAMED -jar paper-26.4.1-83.jar nogui
   ```

   Replace the JAR filename if yours differs. On the first launch, read and accept the Minecraft EULA in `eula.txt`,
   then run the script again.

2. **Native Libraries:**
   JavaCPP usually handles extracting DLLs to `~/.javacpp/cache`. If you encounter `UnsatisfiedLinkError`, double-check
   your
   `PATH` includes CUDA binaries or that the cache is accessible.

   You may need to download
   updated [NVIDIA cuDNN 9.25.0.15 (cudnn-windows-x86_64-9.25.0.15_cuda13-archive.zip)](https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/)
   DLLs and put them somewhere on your PATH.

3. **In-Game Commands:**

   If you get this far, congratulations! 🎉

   The plugin registers the `/ml` command tree:

    * `/ml mode <train|eval>`: Sets up training or eval. Must be run first for other commands to be available
    * `/ml debugger disable`: Permanently disables the debugger and debugger UIs
    * `/ml loglevel <debug|info|warn>`: Changes console logging verbosity.

    - Training Commands:
        * `/ml productionRun`: Disables UI and starts high-speed training.
        * `/ml sprint`: Toggles whether the server sprints.
        * `/ml run`: Toggles the running training
        * `/ml config`: Prints the current config used for training
    - Evaluation Commands:
        * `/ml runs <amount shown>`: Prints all the saved run snapshots in the training directory. You can click the
          snapshots to load them.
        * `/ml load <alias> <experiment> <checkpoint>`: Loads the snapshot file from Experiment #Checkpoint under the
          Alias.
        * `/ml loaded`: Lists the loaded model snapshots and their alias
        * `/ml unload <alias>`: Unloads the model with that alias
        * `/ml match <alias1> <alias2> <episodes>`: Puts Alias1 and Alias2 in an environment to fight
        * `/ml solo <alias> <episodes>`: Puts Alias up against any other entity. Sneak-Right-Click an entity to set as
        * `/ml target <entity>`: Sets the solo evaluation target to this entity.
        * `/ml run`: Toggles the running. Run this after `match` or `solo`.
        * `/ml stop`: Stops the evaluation
        * `/ml productionRun`: Disables the UI and starts high-speed evals.

## Trainings

This project is iterative. The `main` branch always contains the latest version of the agent and environment.

For historical context, here are the key releases:

| Release                                                                                | Description                                                                             |
|:---------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------|
| [**v0.1.0**](https://github.com/TenBitMelon/MachineLearningPlayer/releases/tag/v0.1.0) | First working version. The agent can walk to goal block and turn its head.              |
| [**v0.2.0**](https://github.com/TenBitMelon/MachineLearningPlayer/releases/tag/v0.2.0) | Sumo battles. Only trained for a small bit                                              |
| [**v0.3.0**](https://github.com/TenBitMelon/MachineLearningPlayer/releases/tag/v0.3.0) | Real PVP! Using a sword, bow, and shield in a randomized evironment, kill the opponent. |
| [**v0.4.0**](https://github.com/TenBitMelon/MachineLearningPlayer/releases/tag/v0.4.0) | Additional training runs with tuned rewards so they specialize.                         |
| [**v1.0**](https://github.com/TenBitMelon/MachineLearningPlayer/releases/tag/v1.0)     | Updated to Minecraft 26.4.1 and updated JavaCPP / PyTorch libraries.                    |

# Credits

* TenBitMelon

## Acknowledgements

* [CleanRL](https://docs.cleanrl.dev/) (PPO Implementation).
* [JavaCPP](https://github.com/bytedeco/javacpp)
* [JavaCPP PyTorch](https://github.com/bytedeco/javacpp-presets/tree/master/pytorch)

## AI Use

LLMs wrote the additional JavaAgent that disables features in the PaperMC server jar to improve training performance.
LLMs wrote the plotting code used for the Release screenshots.
Everything else is handcrafted.
