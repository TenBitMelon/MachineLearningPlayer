import com.github.jengelman.gradle.plugins.shadow.tasks.ShadowJar
import io.papermc.paperweight.userdev.internal.setup.UserdevSetupTask

plugins {
    `java-library`
    id("io.papermc.paperweight.userdev") version "2.0.0-beta.17"
    id("xyz.jpenilla.run-paper") version "2.3.1"

//    id("org.bytedeco.gradle-javacpp-platform") version "1.5.12"
    id("org.bytedeco.gradle-javacpp-platform") version "1.5.10"

    id("com.gradleup.shadow") version "8.3.6"
}

group = "com.tenbitmelon.machinelearningplayer"
version = "1.0.0-SNAPSHOT"

java {
    toolchain.languageVersion = JavaLanguageVersion.of(21)
}

ext.set("javacppPlatform", "windows-x86_64")

repositories {
    mavenCentral()
    maven("https://repo.papermc.io/repository/maven-public/") {
        name = "papermc"
    }
    // Resolve archived native presets only from libs, never remote snapshot metadata.
    exclusiveContent {
        forRepository {
            flatDir {
                name = "localBytedeco"
                dirs("libs")
            }
        }
        filter {
            includeModule("org.bytedeco", "pytorch")
            includeModule("org.bytedeco", "cuda")
            includeModule("org.bytedeco", "openblas")
            includeModule("org.bytedeco", "mkl")
        }
    }
}

dependencies {
    paperweight.paperDevBundle("1.21.5-R0.1-SNAPSHOT")

    // LeakLogger uses NativeAllocationTracer, which requires the newer JavaCPP runtime.
    implementation("org.bytedeco:javacpp:1.5.13")
    implementation("org.bytedeco:javacpp:1.5.13:windows-x86_64")

    // Flat-directory artifacts have no transitive metadata, so list their Java and native JARs.
    implementation("org.bytedeco:pytorch:2.7.1-1.5.12-20250613.193524-13")
    implementation("org.bytedeco:pytorch:2.7.1-1.5.12-20250613.193524-13:windows-x86_64-gpu")
    implementation("org.bytedeco:cuda:12.9-9.10-1.5.12-20250612.145546-3")
    implementation("org.bytedeco:cuda:12.9-9.10-1.5.12-20250612.145546-3:windows-x86_64")

    implementation("org.bytedeco:openblas:0.3.29-1.5.12-20250601.130149-30")
    implementation("org.bytedeco:openblas:0.3.29-1.5.12-20250601.130149-30:windows-x86_64")

    implementation("org.bytedeco:mkl:2025.2-1.5.12:windows-x86_64")

    testImplementation(platform("org.junit:junit-bom:5.10.2"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks {
    compileJava {
        options.release = 21
    }
    javadoc {
        options.encoding = Charsets.UTF_8.name()
    }
    test {
        useJUnitPlatform()
        testLogging {
            events("passed", "skipped", "failed")
            showStandardStreams = true
        }
    }

    jar {
        archiveClassifier.set("plain")
        manifest {
            attributes(
                "Class-Path" to configurations.runtimeClasspath.get().joinToString(" ") { "lib/${it.name}" },
            )
        }
    }

    shadowJar {
        archiveClassifier.set("")
        mergeServiceFiles()

        dependencies {
            exclude(dependency("org.bytedeco:.*"))
        }
    }
}

val agentBootstrap by sourceSets.creating {
    java.setSrcDirs(listOf("src/agent/bootstrap"))
}
val agent by sourceSets.creating
val mappedServer = tasks.named<UserdevSetupTask>("paperweightUserdevSetup").flatMap { it.mappedServerJar }

dependencies {
    add(agent.implementationConfigurationName, "org.ow2.asm:asm-tree:9.8")
    add(agent.compileOnlyConfigurationName, files(mappedServer))
}

val agentBootstrapJar by tasks.registering(Jar::class) {
    from(agentBootstrap.output)
    destinationDirectory.set(layout.buildDirectory.dir("agent"))
    archiveFileName.set("mlp-agent-bootstrap.bin")
}

val agentJar by tasks.registering(ShadowJar::class) {
    group = "build"
    description = "Build the standalone Paper optimizer Java agent."
    archiveFileName.set("mlp-server-agent.jar")

    from(agent.output)
    from(agentBootstrapJar) { into("bootstrap") }

    configurations = listOf(project.configurations[agent.runtimeClasspathConfigurationName])

    relocate("org.objectweb.asm", "com.tenbitmelon.mlpagent.internal.asm")
    manifest.attributes("Premain-Class" to "com.tenbitmelon.mlpagent.ServerAgent")
}

tasks.assemble { dependsOn(tasks.shadowJar, agentJar) }

val serverDir = providers.gradleProperty("serverDir")
    .orElse("C:/Users/Aidan/Desktop/Minecraft Servers/Paper Server (Machine Learning Player)")
    .map { file(it) }

tasks.register<Copy>("copyDependencies") {
    description = "Copies the dependency jar files into the plugins folder."
    from(configurations.runtimeClasspath) { include("**/*.jar") }
    into(serverDir.map { it.resolve("plugins/lib") })
}

tasks.register<Copy>("copyJarToServer") {
    description = "Copies the Training Jar to the plugins folder"
    dependsOn("copyDependencies")
    from(tasks.shadowJar.flatMap { it.archiveFile })
    into(serverDir.map { it.resolve("plugins") })
}

tasks.register<Copy>("copyAgentToServer") {
    group = "deployment"
    description = "Install the Java agent and its launchers."
    from(agentJar.flatMap { it.archiveFile })
    into(serverDir.map { it.resolve("agents") })
}

tasks.register("copyAllToServer") {
    group = "deployment"
    description = "Install the plugin, dependencies, Java agent and launchers."
    dependsOn("copyJarToServer", "copyAgentToServer")
}
