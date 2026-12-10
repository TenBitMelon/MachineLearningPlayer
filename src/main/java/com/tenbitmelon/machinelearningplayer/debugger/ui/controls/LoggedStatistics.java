package com.tenbitmelon.machinelearningplayer.debugger.ui.controls;

import com.tenbitmelon.machinelearningplayer.environment.StepResult;

public final class LoggedStatistics {
    private Float bowSelectedSteps = null;
    private Float bowDrawingSteps = null;
    private Float bowFullyDrawnSteps = null;
    private Float shieldUsingSteps = null;
    private Float damageDealt = null;
    private Float damageTaken = null;
    private Float damageBlocked = null;
    private Float arrowsFired = null;
    private Float arrowsHit = null;
    private Float hpDiffOnTerminate = null;
    private int numHpDiffs = 0;
    private Float distanceBetween = null;
    private int numDistances = 0;

    public LoggedStatistics() {}

    public void reset() {
        bowSelectedSteps = null;
        bowDrawingSteps = null;
        bowFullyDrawnSteps = null;
        shieldUsingSteps = null;
        damageDealt = null;
        damageTaken = null;
        damageBlocked = null;
        arrowsFired = null;
        arrowsHit = null;
        hpDiffOnTerminate = null;
        numHpDiffs = 0;
        distanceBetween = null;
        numDistances = 0;
    }

    public void add(LoggedStatistics stats) {
        if (stats.bowSelectedSteps != null) addBowSelectedSteps(stats.bowSelectedSteps);
        if (stats.bowDrawingSteps != null) addBowDrawingSteps(stats.bowDrawingSteps);
        if (stats.bowFullyDrawnSteps != null) addBowFullyDrawnSteps(stats.bowFullyDrawnSteps);
        if (stats.shieldUsingSteps != null) addShieldUsingSteps(stats.shieldUsingSteps);
        if (stats.damageDealt != null) addDamageDealt(stats.damageDealt);
        if (stats.damageTaken != null) addDamageTaken(stats.damageTaken);
        if (stats.damageBlocked != null) addDamageBlocked(stats.damageBlocked);
        if (stats.arrowsFired != null) addArrowsFired(stats.arrowsFired);
        if (stats.arrowsHit != null) addArrowsHit(stats.arrowsHit);
        if (stats.hpDiffOnTerminate != null) addHpDiffOnTerminate(stats.hpDiffOnTerminate, stats.numHpDiffs);
        if (stats.distanceBetween != null) addDistanceBetween(stats.distanceBetween, stats.numDistances);
    }

    public void addBowSelectedSteps(float number) {
        if (bowSelectedSteps == null) bowSelectedSteps = 0f;
        bowSelectedSteps += number;
    }

    public void addBowSelectedSteps(boolean bool) {
        addBowSelectedSteps(bool ? 1 : 0);
    }

    public void addBowDrawingSteps(float number) {
        if (bowDrawingSteps == null) bowDrawingSteps = 0f;
        bowDrawingSteps += number;
    }

    public void addBowDrawingSteps(boolean bool) {
        addBowDrawingSteps(bool ? 1 : 0);
    }

    public void addBowFullyDrawnSteps(float number) {
        if (bowFullyDrawnSteps == null) bowFullyDrawnSteps = 0f;
        bowFullyDrawnSteps += number;
    }

    public void addBowFullyDrawnSteps(boolean bool) {
        addBowFullyDrawnSteps(bool ? 1 : 0);
    }

    public void addShieldUsingSteps(float number) {
        if (shieldUsingSteps == null) shieldUsingSteps = 0f;
        shieldUsingSteps += number;
    }

    public void addShieldUsingSteps(boolean bool) {
        addShieldUsingSteps(bool ? 1 : 0);
    }

    public void addDamageDealt(float number) {
        if (damageDealt == null) damageDealt = 0f;
        damageDealt += number;
    }

    public void addDamageTaken(float number) {
        if (damageTaken == null) damageTaken = 0f;
        damageTaken += number;
    }

    public void addDamageBlocked(float number) {
        if (damageBlocked == null) damageBlocked = 0f;
        damageBlocked += number;
    }

    public void addArrowsFired(float number) {
        if (arrowsFired == null) arrowsFired = 0f;
        arrowsFired += number;
    }

    public void addArrowsFired(boolean bool) {
        addArrowsFired(bool ? 1 : 0);
    }

    public void addArrowsHit(float number) {
        if (arrowsHit == null) arrowsHit = 0f;
        arrowsHit += number;
    }

    public void addArrowsHit(boolean bool) {
        addArrowsHit(bool ? 1 : 0);
    }

    public void addHpDiffOnTerminate(float number) {
        addHpDiffOnTerminate(number, 1);
    }

    public void addHpDiffOnTerminate(float number, int nums) {
        if (hpDiffOnTerminate == null) hpDiffOnTerminate = 0f;
        hpDiffOnTerminate += number;
        numHpDiffs += nums;
    }

    public void addDistanceBetween(float number) {
        addDistanceBetween(number, 1);
    }

    public void addDistanceBetween(float number, int nums) {
        if (distanceBetween == null) distanceBetween = 0f;
        distanceBetween += number;
        numDistances += nums;
    }

    public Float bowSelectedSteps() {return bowSelectedSteps;}

    public Float bowDrawingSteps() {return bowDrawingSteps;}

    public Float bowFullyDrawnSteps() {return bowFullyDrawnSteps;}

    public Float shieldUsingSteps() {return shieldUsingSteps;}

    public Float damageDealt() {return damageDealt;}

    public Float damageTaken() {return damageTaken;}

    public Float damageBlocked() {return damageBlocked;}

    public Float arrowsFired() {return arrowsFired;}

    public Float arrowsHit() {return arrowsHit;}

    public Float avgHpDiffOnTerminate() {return hpDiffOnTerminate == null ? null : hpDiffOnTerminate / numHpDiffs;}

    public Float avgDistanceBetween() {return distanceBetween == null ? null : distanceBetween / numDistances;}

}
