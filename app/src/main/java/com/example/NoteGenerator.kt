package com.example

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max

/**
 * Validator hasil NoteChart terhadap timestamp deteksi audio asli.
 * Memastikan tidak ada not karangan, tidak ada pergeseran ke grid BPM, dan memeriksa
 * cakupan melodi dari Intro hingga Outro untuk ditampilkan di Mode Debug Audio.
 */
object ChartValidator {

    fun validate(
        chart: NoteChart,
        analysis: AnalysisResult,
        rejectedLowConfidenceCount: Int = 0,
    ): ChartValidationReport {
        val totalNotes = chart.notes.size
        val melodyNotes = chart.notes.count { it.source == NoteSource.MELODY || it.source == NoteSource.GUITAR }
        val secondaryNotes = chart.notes.count { it.source == NoteSource.SECONDARY }
        val drumNotes = chart.notes.count { it.source == NoteSource.DRUM }

        var alignedCount = 0
        var maxErr = 0L
        var confSum = 0f

        for (note in chart.notes) {
            confSum += note.confidence
            val nearestErr = if (analysis.onsets.isEmpty()) {
                Long.MAX_VALUE
            } else {
                findNearestOnsetErrorMs(analysis.onsets, note.timeMs)
            }
            if (nearestErr <= 12L) alignedCount++
            if (nearestErr != Long.MAX_VALUE && nearestErr > maxErr) maxErr = nearestErr
        }

        val alignedPct = if (totalNotes > 0) (alignedCount * 100f / totalNotes) else 100f
        val avgConf = if (totalNotes > 0) (confSum / totalNotes) else 0f

        // Bagi lagu menjadi 5 segmen struktural untuk memeriksa cakupan Intro..Outro
        val dur = chart.durationMs.coerceAtLeast(1L)
        val labels = arrayOf("Intro", "Verse", "Reff", "Interlude", "Outro")
        val sections = ArrayList<SectionCoverage>(5)
        for (i in 0 until 5) {
            val start = (dur * i) / 5L
            val end = (dur * (i + 1)) / 5L
            val inSec = chart.notes.filter {
                if (i == 4) it.timeMs in start..end else it.timeMs >= start && it.timeMs < end
            }
            val melC = inSec.count { it.source.isMelodic }
            val drmC = inSec.count { it.source == NoteSource.DRUM }
            val secConf = if (inSec.isNotEmpty()) inSec.map { it.confidence }.average().toFloat() else 0f
            sections.add(SectionCoverage(labels[i], start, end, melC, drmC, secConf))
        }

        val emptySections = sections.filter { it.melodyNotes + it.drumNotes == 0 }.map { it.label }
        val drumHeavy = sections.filter { it.drumNotes > it.melodyNotes && it.drumNotes >= 3 }.map { it.label }
        val summary = when {
            totalNotes == 0 -> "Tidak ada not terdeteksi — audio mungkin terlalu sunyi atau tidak memiliki melodi jelas."
            alignedPct < 98f -> "Peringatan: ${"%.1f".format(alignedPct)}% not selaras onset (cek edit manual)."
            emptySections.isNotEmpty() -> "Selaras ${"%.0f".format(alignedPct)}% • Bagian hening/minim: ${emptySections.joinToString(", ")}."
            drumHeavy.isNotEmpty() -> "Selaras ${"%.0f".format(alignedPct)}% • Dominan drum di: ${drumHeavy.joinToString(", ")}."
            else -> "Valid ${"%.0f".format(alignedPct)}% • Melodi aktif merata dari Intro sampai Outro."
        }

        return ChartValidationReport(
            totalNotes = totalNotes,
            melodyNotes = melodyNotes,
            secondaryNotes = secondaryNotes,
            drumNotes = drumNotes,
            alignedPercent = alignedPct,
            maxTimingErrorMs = maxErr,
            avgConfidence = avgConf,
            rejectedLowConfidenceCount = rejectedLowConfidenceCount,
            sections = sections,
            summaryNote = summary,
        )
    }

    private fun findNearestOnsetErrorMs(onsets: List<DetectedOnset>, timeMs: Long): Long {
        var lo = 0
        var hi = onsets.lastIndex
        while (lo <= hi) {
            val mid = (lo + hi) ushr 1
            if (onsets[mid].timeMs < timeMs) lo = mid + 1 else hi = mid - 1
        }
        var best = Long.MAX_VALUE
        if (lo in onsets.indices) best = minOf(best, abs(onsets[lo].timeMs - timeMs))
        if (lo - 1 in onsets.indices) best = minOf(best, abs(onsets[lo - 1].timeMs - timeMs))
        return best
    }
}

/**
 * NoteGenerator v6 — Chart Melodi Adaptif Lokal, Validasi Onset Asli, Tanpa Filler BPM:
 * - Memakai `localProminence` dan `confidence` sehingga intro/verse/interlude/solo yang lebih lembut
 *   TIDAK terhapus oleh kerasnya reff/chorus!
 * - Menolak artefak berkeyakinan sangat rendah (`confidence < 0.22f`) alih-alih mengarang not.
 * - Mempertahankan timestamp nada asli (zero BPM-grid snapping), durasi sustain, & pitch MIDI lintas-instrumen.
 * - Melodi selalu prioritas utama; drum hanya menjadi alternatif saat melodi benar-benar tidak aktif.
 */
class NoteGenerator {

    var lastValidationReport: ChartValidationReport? = null
        private set

    fun generateChart(
        trackId: String,
        difficulty: Difficulty,
        analysis: AnalysisResult,
        cacheKey: String = trackId,
    ): NoteChart {
        val maxLane = difficulty.maxLaneIndex.coerceIn(0, NoteChart.LANE_COUNT - 1)
        val laneCountActive = maxLane + 1
        val durationSec = (analysis.durationMs / 1000f).coerceAtLeast(4f)

        // Ambang keyakinan minimal agar noise lemah tidak menjadi not palsu
        val minConfidence = when (difficulty) {
            Difficulty.EASY -> 0.34f
            Difficulty.NORMAL -> 0.27f
            Difficulty.HARD -> 0.22f
            Difficulty.EXPERT -> 0.18f
        }
        // Gunakan gabungan kekuatan global & prominensi lokal agar intro lembut tetap lolos!
        val minScore = difficulty.energyThreshold * 0.78f
        var rejectedLowConf = 0

        var candidateOnsets = analysis.onsets.filter { onset ->
            val effectiveEnergy = max(onset.strength, onset.localProminence * 0.88f)
            val confOk = onset.confidence >= minConfidence || (onset.source.isMelodic && onset.pitchConfidence >= 0.45f)
            val energyOk = if (onset.isLegatoTransition) effectiveEnergy >= minScore * 0.76f else effectiveEnergy >= minScore
            val keep = confOk && energyOk
            if (!keep) rejectedLowConf++
            keep
        }

        if (candidateOnsets.size < 4 && analysis.onsets.isNotEmpty()) {
            val fallbackConf = analysis.onsets.filter { it.confidence >= 0.24f }
            if (fallbackConf.isNotEmpty()) {
                val p30 = fallbackConf.map { max(it.strength, it.localProminence) }.sorted()[(fallbackConf.size * 0.30f).toInt()]
                candidateOnsets = fallbackConf.filter { max(it.strength, it.localProminence) >= p30 }
            }
        }

        // Batasi hanya bila terlalu ekstrem padat agar tetap nyaman dimainkan pada difficulty terkait
        val maxAllowed = (durationSec * difficulty.maxNotesPerSec).toInt().coerceAtLeast(32)
        if (candidateOnsets.size > maxAllowed) {
            val sortedByPriority = candidateOnsets.sortedWith(
                compareByDescending<DetectedOnset> {
                    when (it.source) {
                        NoteSource.MELODY, NoteSource.GUITAR -> 2
                        NoteSource.SECONDARY -> 1
                        NoteSource.DRUM -> 0
                    }
                }
                    .thenByDescending { it.confidence * 0.45f + it.salience * 0.25f + it.strength * 0.30f }
            ).take(maxAllowed)
            candidateOnsets = sortedByPriority.sortedBy { it.timeMs }
        }

        val minSpacingForDiff = when (difficulty) {
            Difficulty.EASY -> 340L
            Difficulty.NORMAL -> 195L
            Difficulty.HARD -> 118L
            Difficulty.EXPERT -> 78L
        }

        // Saring bentrokan rapat dengan mempertahankan serangan yang lebih kuat & berkeyakinan lebih tinggi
        val spacedOnsets = ArrayList<DetectedOnset>(candidateOnsets.size)
        for (o in candidateOnsets) {
            val prev = spacedOnsets.lastOrNull()
            if (prev == null || (o.timeMs - prev.timeMs) >= minSpacingForDiff) {
                spacedOnsets.add(o)
            } else {
                // Melodi selalu menang atas fallback drum dalam jendela jarak yang sama
                val curBeatsPrev = when {
                    o.source.isMelodic && !prev.source.isMelodic -> true
                    !o.source.isMelodic && prev.source.isMelodic -> false
                    else -> {
                        val prevPrio = prev.strength * 0.58f + prev.confidence * 0.42f
                        val curPrio = o.strength * 0.58f + o.confidence * 0.42f
                        curPrio > prevPrio * 1.06f
                    }
                }
                if (curBeatsPrev) {
                    spacedOnsets[spacedOnsets.lastIndex] = o
                }
            }
        }
        candidateOnsets = spacedOnsets

        // Normalisasi pitch & spektral relatif terhadap melodi asli lagu
        val rawPitchScores = FloatArray(candidateOnsets.size) { i -> computeUniversalPitchScore(candidateOnsets[i]) }
        val sortedPitch = rawPitchScores.clone().also { it.sort() }
        val pMin = sortedPitch.firstOrNull() ?: 0f
        val pMax = sortedPitch.lastOrNull() ?: 1f
        val pSpan = (pMax - pMin).coerceAtLeast(0.08f)

        val notes = ArrayList<Note>(candidateOnsets.size + 24)
        val laneCounts = IntArray(laneCountActive)
        val lastSeenIndex = IntArray(laneCountActive) { -10 }
        val recentLanes = ArrayDeque<Int>(16)

        var nextId = 1L
        var lastTimeMs = -10_000L
        var lastLane = laneCountActive / 2
        var sameLaneStreak = 0
        var lastPitchNorm = 0.5f
        var melodicDir = 1
        var noteSequenceIdx = 0

        for ((index, onset) in candidateOnsets.withIndex()) {
            val eventTime = onset.timeMs.coerceAtLeast(0L)

            val rawPitch = rawPitchScores[index]
            val rankNorm = empiricalPercentile(sortedPitch, rawPitch)
            val minMaxNorm = ((rawPitch - pMin) / pSpan).coerceIn(0f, 1f)
            val blendedPitch = if (onset.source.isMelodic && onset.pitchConfidence >= 0.16f && onset.pitchHz > 0f) {
                (minMaxNorm * 0.62f + rankNorm * 0.38f).coerceIn(0f, 0.9999f)
            } else {
                (rankNorm * 0.78f + minMaxNorm * 0.22f).coerceIn(0f, 0.9999f)
            }

            val pitchLane = if (onset.source == NoteSource.DRUM) {
                mapDrumToLane(onset, maxLane)
            } else {
                (blendedPitch * laneCountActive).toInt().coerceIn(0, maxLane)
            }

            val deltaPitch = blendedPitch - lastPitchNorm
            if (abs(deltaPitch) > 0.045f) {
                melodicDir = if (deltaPitch > 0f) 1 else -1
            }

            val chosenLane = chooseBalancedMusicalLane(
                pitchLane = pitchLane,
                lastLane = lastLane,
                sameLaneStreak = sameLaneStreak,
                melodicDir = melodicDir,
                onset = onset,
                deltaTimeMs = eventTime - lastTimeMs,
                noteIdx = noteSequenceIdx,
                laneCount = laneCountActive,
                laneCounts = laneCounts,
                lastSeenIndex = lastSeenIndex,
                recentLanes = recentLanes,
            )

            // Sustain/hold note untuk SEMUA instrumen melodi dengan durasi dering harmonik nyata
            val nextEventTime = candidateOnsets.getOrNull(index + 1)?.timeMs ?: (analysis.durationMs - 150L)
            val availableGap = (nextEventTime - eventTime - 70L).coerceAtLeast(0L)
            val sustainMs = if (onset.source.isMelodic && onset.sustainMs >= 280L && availableGap >= 230L) {
                val minHold = if (difficulty == Difficulty.EASY) 360L else 260L
                val rawHold = onset.sustainMs.coerceAtMost(availableGap).coerceAtMost(2200L)
                if (rawHold >= minHold) rawHold else 0L
            } else {
                0L
            }

            val normalizedSource = if (onset.source == NoteSource.GUITAR) NoteSource.MELODY else onset.source
            notes.add(
                Note(
                    id = nextId++,
                    timeMs = eventTime,
                    lane = chosenLane,
                    durationMs = sustainMs,
                    energy = onset.strength,
                    source = normalizedSource,
                    pitchHz = if (onset.source.isMelodic) onset.pitchHz else 0f,
                    confidence = onset.confidence,
                )
            )
            recordLane(chosenLane, noteSequenceIdx, laneCounts, lastSeenIndex, recentLanes)
            sameLaneStreak = if (chosenLane == lastLane) sameLaneStreak + 1 else 1
            noteSequenceIdx++

            // Chord 2-note (termasuk sustained HOLD chord!) bila multi-pitch harmonik terkonfirmasi sebagai chord nyata
            val allowChord = onset.source.isMelodic && !onset.isLegatoTransition && maxLane >= 2 &&
                onset.isChordLike && onset.confidence >= 0.42f && when (difficulty) {
                    Difficulty.EASY -> false
                    Difficulty.NORMAL -> (sustainMs >= 260L && onset.strength >= 0.66f) || (onset.strength >= 0.74f && index % 3 == 0)
                    Difficulty.HARD -> onset.strength >= 0.58f
                    Difficulty.EXPERT -> onset.strength >= 0.52f
                }
            if (allowChord) {
                val partnerLane = chooseChordPartnerLane(
                    primaryLane = chosenLane,
                    laneCount = laneCountActive,
                    laneCounts = laneCounts,
                    recentLanes = recentLanes,
                    noteIdx = noteSequenceIdx,
                )
                if (partnerLane != chosenLane) {
                    notes.add(
                        Note(
                            id = nextId++,
                            timeMs = eventTime,
                            lane = partnerLane,
                            durationMs = sustainMs,
                            energy = onset.strength * 0.9f,
                            source = NoteSource.SECONDARY,
                            pitchHz = onset.pitchHz,
                            confidence = (onset.confidence * 0.92f).coerceIn(0f, 1f),
                        )
                    )
                    recordLane(partnerLane, noteSequenceIdx, laneCounts, lastSeenIndex, recentLanes)
                    noteSequenceIdx++
                }
            }

            lastTimeMs = eventTime
            lastLane = chosenLane
            lastPitchNorm = blendedPitch
        }

        val sortedNotes = notes.sortedWith(compareBy<Note> { it.timeMs }.thenBy { it.lane })
        val chart = NoteChart(
            trackId = trackId,
            difficulty = difficulty,
            bpm = analysis.bpm,
            durationMs = analysis.durationMs,
            notes = sortedNotes,
            beatGridMs = analysis.beatGridMs,
            waveformPeaks = analysis.waveformPeaks,
            isCustomEdited = false,
            cacheKey = cacheKey,
            cacheVersion = ChartStorage.CACHE_VERSION,
            bpmConfidence = analysis.bpmConfidence,
        )
        lastValidationReport = ChartValidator.validate(chart, analysis, rejectedLowConf)
        return chart
    }

    private fun computeUniversalPitchScore(onset: DetectedOnset): Float {
        if (onset.source.isMelodic && onset.pitchConfidence >= 0.14f && onset.pitchHz > 0f) {
            val midi = 69.0 + 12.0 * (ln(onset.pitchHz / 440.0) / ln(2.0))
            // Rentang universal: D2 (~38, bass melodis/cello) hingga E7 (~100, flute/biola)
            return ((midi - 38.0) / 62.0).toFloat().coerceIn(0f, 1f)
        }
        return (onset.centroidNorm * 0.56f + onset.highRatio * 0.32f - onset.bassRatio * 0.34f + 0.34f)
            .coerceIn(0f, 1f)
    }

    private fun mapDrumToLane(onset: DetectedOnset, maxLane: Int): Int {
        val ratio = when {
            onset.bassRatio >= 0.45f -> 0.10f
            onset.highRatio >= 0.45f -> 0.90f
            else -> (0.35f + onset.centroidNorm * 0.35f)
        }
        return (ratio * (maxLane + 1)).toInt().coerceIn(0, maxLane)
    }

    private fun empiricalPercentile(sorted: FloatArray, value: Float): Float {
        if (sorted.size <= 1) return 0.5f
        var lo = 0
        var hi = sorted.size
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (sorted[mid] < value) lo = mid + 1 else hi = mid
        }
        return (lo.toFloat() / (sorted.size - 1).coerceAtLeast(1)).coerceIn(0f, 0.9999f)
    }

    private fun chooseBalancedMusicalLane(
        pitchLane: Int,
        lastLane: Int,
        sameLaneStreak: Int,
        melodicDir: Int,
        onset: DetectedOnset,
        deltaTimeMs: Long,
        noteIdx: Int,
        laneCount: Int,
        laneCounts: IntArray,
        lastSeenIndex: IntArray,
        recentLanes: ArrayDeque<Int>,
    ): Int {
        val totalSoFar = noteIdx.coerceAtLeast(1)
        val expectedShare = 1f / laneCount
        val windowSize = recentLanes.size.coerceAtLeast(1)

        var bestLane = pitchLane
        var bestScore = Float.NEGATIVE_INFINITY

        for (candidate in 0 until laneCount) {
            val distFromPitch = abs(candidate - pitchLane)
            // Prioritaskan kontur pitch melodi asli agar naik-turun nada terasa alami!
            // Untuk drum non-melodik, bobot pitch lebih lentur agar kick tidak menumpuk di Lane 0.
            val pitchWeight = when {
                onset.source == NoteSource.DRUM -> 0.28f
                onset.pitchConfidence >= 0.18f && onset.pitchHz > 0f -> 1.15f
                else -> 0.62f
            }
            var score = 1.6f - distFromPitch * pitchWeight

            // Bila nada melodi benar-benar sama diulang 1-2x, tetap izinkan jalur sama agar autentik;
            // hanya cegah pengulangan jalur monoton >=3 kali bila pitch kurang yakin.
            if (candidate == lastLane) {
                score -= when {
                    onset.source == NoteSource.DRUM -> if (sameLaneStreak >= 2) 1.95f else 0.72f
                    onset.source.isMelodic && onset.pitchConfidence >= 0.22f && candidate == pitchLane && sameLaneStreak < 3 -> 0.0f
                    sameLaneStreak >= 3 -> 1.45f
                    sameLaneStreak >= 2 -> 0.75f
                    deltaTimeMs < 200L && onset.pitchConfidence < 0.22f -> 0.60f
                    else -> 0.10f
                }
            }

            // Melodi mengikuti kontur pitch asli (penyeimbang sangat ringan).
            // Drum non-melodik tetap disebar seimbang agar kick tidak menumpuk di Lane 0!
            val balanceScale = when {
                onset.source == NoteSource.DRUM -> 2.8f
                onset.pitchConfidence >= 0.20f -> 0.48f
                else -> 1.0f
            }
            val globalShare = laneCounts[candidate].toFloat() / totalSoFar
            score += (expectedShare - globalShare) * (0.65f * balanceScale)

            var localCount = 0
            for (r in recentLanes) if (r == candidate) localCount++
            val localShare = localCount.toFloat() / windowSize
            if (recentLanes.size >= laneCount) {
                score += (expectedShare - localShare) * (0.50f * balanceScale)
            }

            val age = noteIdx - lastSeenIndex[candidate]
            if (age >= laneCount * 3) {
                score += ((age - (laneCount * 3)) * 0.06f).coerceAtMost(0.35f) * balanceScale
            }

            val handJump = abs(candidate - lastLane)
            if (deltaTimeMs < 180L && handJump > 2) {
                score -= (handJump - 2) * 0.42f
            } else if (handJump == 1 && (candidate - lastLane) == melodicDir) {
                score += 0.28f
            }

            if (score > bestScore) {
                bestScore = score
                bestLane = candidate
            }
        }
        return bestLane
    }

    private fun chooseChordPartnerLane(
        primaryLane: Int,
        laneCount: Int,
        laneCounts: IntArray,
        recentLanes: ArrayDeque<Int>,
        noteIdx: Int,
    ): Int {
        val preferredOffsets = if (noteIdx % 2 == 0) intArrayOf(2, -2, 3, -3, 1, -1) else intArrayOf(-2, 2, -3, 3, -1, 1)
        var bestPartner = primaryLane
        var bestScore = Float.NEGATIVE_INFINITY
        val total = noteIdx.coerceAtLeast(1)

        for (off in preferredOffsets) {
            val c = primaryLane + off
            if (c !in 0 until laneCount || c == primaryLane) continue
            val globalShare = laneCounts[c].toFloat() / total
            var localCount = 0
            for (r in recentLanes) if (r == c) localCount++
            val intervalBonus = when (abs(off)) {
                2 -> 0.35f
                3 -> 0.22f
                else -> 0.10f
            }
            val score = intervalBonus - globalShare * 2.2f - localCount * 0.16f
            if (score > bestScore) {
                bestScore = score
                bestPartner = c
            }
        }
        return bestPartner
    }

    private fun recordLane(
        lane: Int,
        noteIdx: Int,
        laneCounts: IntArray,
        lastSeenIndex: IntArray,
        recentLanes: ArrayDeque<Int>,
    ) {
        laneCounts[lane]++
        lastSeenIndex[lane] = noteIdx
        recentLanes.addLast(lane)
        if (recentLanes.size > 14) {
            recentLanes.removeFirst()
        }
    }
}
