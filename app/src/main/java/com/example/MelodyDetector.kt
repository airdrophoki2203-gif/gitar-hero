package com.example

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * MelodyDetector v6 — Mesin DSP Universal Pendeteksi Melodi Lintas-Instrumen (Offline, Ringan Android).
 *
 * Peningkatan utama v6 dibanding v5:
 * 1. Rentang semitone diperluas ke D2 (73.4 Hz, MIDI 38) s.d. F#7 (2960 Hz, MIDI 102) = 65 semitone,
 *    mencakup bass melodis, cello, gitar, piano/keyboard, terompet, saksofon, biola, flute, dan synth.
 * 2. Local Spectral Whitening (pengurangan rata-rata spektral lokal) agar nada melodi tetap menonjol
 *    di tengah reff/chorus penuh, reverb tebal, dan chord pengiring.
 * 3. Estimasi multi-pitch (hingga 4 kandidat) dengan supresi harmonik & preferensi top-voice yang adaptif
 *    terhadap instrumen rendah solo (cello / bass melodis).
 * 4. Pelacakan kontur melodi dua-tahap (bridging dropout 1–2 frame + kontinuitas oktaf/semitone)
 *    agar melodi intro, verse, reff, interlude, dan solo tidak terputus.
 * 5. Estimasi sustain berbasis korelasi kosinus spektrum harmonik + toleransi vibrato.
 * 6. Helper ekstraksi spektrogram 24-pita logaritmik untuk Mode Debug Audio.
 *
 * Catatan jujur: algoritma ini berbasis DSP murni 100% offline tanpa model AI neural besar (seperti Demucs/Basic-Pitch).
 * Pada rekaman full-band yang sangat padat, vokal dan instrumen lead yang berbagi rentang frekuensi & timbre
 * tetap berpotensi tercampur sebagian.
 */
object MelodyDetector {

    /** Rentang pitch melodi universal: MIDI 38 (D2 ~73.4 Hz) s.d. MIDI 102 (F#7 ~2960 Hz) */
    const val SEMITONE_COUNT = 65
    const val BASE_MIDI = 38 // D2 (~73.4 Hz)
    const val MIN_MELODY_HZ = 70f // mencakup bass melodis, cello, & gitar rendah
    const val MAX_MELODY_HZ = 2600f // mencakup lead flute/biola/piano tinggi
    const val MAX_POLY_PEAKS = 4
    const val DEBUG_SPEC_BANDS = 24
    const val DEBUG_SPEC_MIN_HZ = 80f
    const val DEBUG_SPEC_MAX_HZ = 4000f

    val semitoneFreqs = FloatArray(SEMITONE_COUNT) { idx ->
        (440.0 * 2.0.pow((BASE_MIDI + idx - 69) / 12.0)).toFloat()
    }

    /**
     * Kurva bobot perseptual register melodi:
     * - Bass pengiring (< 165 Hz / MIDI < 52) ditekan saat melodi tengah/tinggi aktif.
     * - Jika bass/cello menjadi satu-satunya suara melodis tonal, allowLowSoloBass mengangkat bobotnya.
     */
    val melodyRegisterWeights = FloatArray(SEMITONE_COUNT) { idx ->
        val midi = BASE_MIDI + idx
        when {
            midi < 45 -> 0.36f + (midi - 38) * 0.02f      // D2..G#2: sub-bass / melodic bass
            midi < 52 -> 0.50f + (midi - 45) * 0.055f     // A2..D#3: gitar/piano rendah
            midi < 57 -> 0.885f + (midi - 52) * 0.023f    // E3..G#3: transisi ke inti melodi
            midi <= 88 -> 1.00f                           // A3..E6: inti gitar, piano, terompet, biola, sax
            midi <= 96 -> 1.00f - (midi - 88) * 0.032f    // F6..C7: flute/biola tinggi
            else -> 0.74f - (midi - 96) * 0.04f
        }.coerceIn(0.32f, 1.0f)
    }

    class SpectralFrame(
        val timeMs: Long,
        val rms: Float,
        val subBassEnergy: Float,        // 35..175 Hz (kick drum & bass pengiring)
        val lowMidEnergy: Float,         // 175..420 Hz (cello, low guitar, accompaniment piano chords)
        val melodyBandEnergy: Float,     // 180..3600 Hz (inti hampir semua melodi)
        val highAirEnergy: Float,        // 3600..5500 Hz (hi-hat, cymbal, breath/brass air)
        val melodyFlux: Float,           // serangan positif pita melodi (180..3600 Hz)
        val salienceFlux: Float,         // perubahan positif pada CQT semitone bank (menangkap legato/bowed!)
        val drumFlux: Float,             // serangan positif perkusif (sub-bass kick + noise tinggi)
        val broadbandFlux: Float,        // total flux untuk estimasi BPM & ketukan
        val spectralFlatness: Float,     // 0=tonal murni, 1=noise (snare/cymbal)
        val tonalPeakRatio: Float,       // konsentrasi energi di puncak harmonik sempit
        val centroidNorm: Float,
        val bassRatio: Float,
        val midRatio: Float,
        val highRatio: Float,
        val semitoneBins: FloatArray,    // 65 pita log CQT-like (D2..F#7)
        val salienceBins: FloatArray,    // 65 skor Harmonic Pitch Salience (sudah di-whitening)
        val polyPitchesHz: FloatArray,   // hingga 4 kandidat pitch simultan dominan
        val polySaliences: FloatArray,   // kekuatan salience tiap kandidat polifonik
        val polyCount: Int,
        val primaryPitchHz: Float,
        val pitchConfidence: Float,
        val isChordLike: Boolean,
        val topVoiceDominance: Float,
        val harmonicCentroidHz: Float,
        val rawPeakEnergy: Float,
        val debugBands: FloatArray,      // 24 pita log terkompresi untuk Mode Debug Audio
    )

    data class HpssFrameScores(
        val harmonicRatio: Float,
        val percussiveRatio: Float,
        val melodyActivation: Float,
        val drumActivation: Float,
        val harmonicEnergy: Float,
        val tonalStability: Float,
    )

    data class PolyExtraction(
        val salienceBins: FloatArray,
        val polyPitchesHz: FloatArray,
        val polySaliences: FloatArray,
        val polyCount: Int,
        val topPitchHz: Float,
        val confidence: Float,
        val isChordLike: Boolean,
        val topVoiceDominance: Float,
        val rawPeakEnergy: Float,
    )

    fun estimatePitchAutocorr(
        ring: FloatArray,
        ringPos: Int,
        sampleRate: Int,
        minHz: Float = MIN_MELODY_HZ,
        maxHz: Float = 1050f,
    ): Pair<Float, Float> {
        val n = ring.size
        val mask = n - 1
        // Batasi minLag >= 10 sampel (@11025Hz -> <=1050Hz) agar korelasi lag-kecil (mis. lag=4 pada lagu penuh)
        // TIDAK pernah membajak pitch menjadi nada palsu 2600 Hz (E7)!
        val minLag = (sampleRate / maxHz).toInt().coerceAtLeast(10)
        val maxLag = (sampleRate / minHz).toInt().coerceAtMost(n / 2 - 2)
        if (maxLag <= minLag + 4) return 0f to 0f

        val segLen = min(n, max(512, (n * 3) / 4))
        val start = (ringPos + n - segLen) and mask
        var mean = 0f
        for (i in 0 until segLen) mean += ring[(start + i) and mask]
        mean /= segLen

        var energy0 = 0f
        val x = FloatArray(segLen)
        for (i in 0 until segLen) {
            val v = ring[(start + i) and mask] - mean
            x[i] = v
            energy0 += v * v
        }
        if (energy0 < 0.0005f) return 0f to 0f // sensitif untuk intro piano / solo pelan!

        val corr = FloatArray(maxLag + 1)
        // Hitung korelasi mulai dari lag 1 untuk mendeteksi lembah sejati (valley-then-peak)
        var valleySeen = false
        for (lag in 1..maxLag) {
            var num = 0f
            var denB = 0f
            val count = segLen - lag
            if (count <= 24) continue
            var i = 0
            while (i < count) {
                val a = x[i]
                val b = x[i + lag]
                num += a * b
                denB += b * b
                i++
            }
            val denom = sqrt((energy0 * denB).coerceAtLeast(1e-8f))
            corr[lag] = (num / denom).coerceIn(-1f, 1f)
        }

        // Hanya terima puncak periodik SETELAH kurva autokorelasi turun ke bawah 0.45 (menghilangkan artefak low-pass!)
        var bestLag = -1
        var bestCorr = 0f
        for (lag in 2 until maxLag) {
            val c = corr[lag]
            if (c < 0.45f) valleySeen = true
            if (valleySeen && lag in minLag until maxLag) {
                if (c >= corr[lag - 1] && c >= corr[lag + 1] && c > bestCorr) {
                    bestCorr = c
                    bestLag = lag
                }
            }
        }

        if (bestLag < minLag || bestCorr < 0.34f) return 0f to 0f

        // Hindari octave-error ke bawah bila puncak setengah lag juga sejati dan kuat
        var chosenLag = bestLag
        val halfLag = bestLag / 2
        if (halfLag >= minLag + 1) {
            var localBest = halfLag
            var localMax = -1f
            val rStart = max(minLag, halfLag - 2)
            val rEnd = min(maxLag - 1, halfLag + 2)
            for (l in rStart..rEnd) {
                val c = corr[l]
                if (c > localMax && c >= corr[l - 1] && c >= corr[l + 1]) {
                    localMax = c
                    localBest = l
                }
            }
            if (localMax >= bestCorr * 0.88f && localMax >= 0.36f) {
                chosenLag = localBest
            }
        }

        var refinedLag = chosenLag.toFloat()
        if (chosenLag in (minLag + 1) until maxLag) {
            val y1 = corr[chosenLag - 1]
            val y2 = corr[chosenLag]
            val y3 = corr[chosenLag + 1]
            val d = y1 - 2f * y2 + y3
            if (abs(d) > 1e-6f) {
                refinedLag += (0.5f * (y1 - y3) / d).coerceIn(-0.5f, 0.5f)
            }
        }

        val hz = (sampleRate / refinedLag).coerceIn(minHz, maxHz)
        val conf = ((corr[chosenLag] - 0.24f) / 0.62f).coerceIn(0f, 1f)
        return hz to conf
    }

    /**
     * Harmonic Pitch Salience dengan **Local Spectral Whitening** agar puncak melodi
     * tetap tajam di tengah campuran full-band (reff/chorus dengan reverb, chord, dan drum).
     */
    fun extractHarmonicPolyphony(
        semitoneBins: FloatArray,
        magSpectrum: FloatArray,
        binHz: Float,
        spectralFlatness: Float,
        allowLowSoloBass: Boolean,
    ): PolyExtraction {
        val specLen = magSpectrum.size
        // Local spectral whitening (kurangi lantai energi rata-rata ±7 bin untuk menonjolkan puncak tonal!)
        val whitened = FloatArray(specLen)
        val smoothHalf = 6
        val prefix = FloatArray(specLen + 1)
        for (k in 0 until specLen) prefix[k + 1] = prefix[k] + magSpectrum[k]
        for (k in 1 until specLen) {
            val ws = max(1, k - smoothHalf)
            val we = min(specLen - 1, k + smoothHalf)
            val localMean = (prefix[we + 1] - prefix[ws]) / (we - ws + 1)
            val raw = magSpectrum[k]
            // Gabung 58% energi ter-whitening + 42% energi asli agar melodi lembut di intro tetap terbaca
            whitened[k] = max(0f, raw - localMean * 0.68f) * 0.62f + raw * 0.38f
        }

        val salience = FloatArray(SEMITONE_COUNT)
        val harmonicWeights = floatArrayOf(1.00f, 0.64f, 0.44f, 0.28f, 0.16f)
        val maxBin = specLen - 1
        var rawMax = 0f
        var sumSalience = 0f

        for (i in 0 until SEMITONE_COUNT) {
            val f0 = semitoneFreqs[i]
            var s = 0f
            var presentHarmonics = 0
            for (h in 1..harmonicWeights.size) {
                val hFreq = f0 * h
                val bCenter = hFreq / binHz
                if (bCenter >= maxBin - 1) break
                val bInt = bCenter.toInt().coerceIn(1, maxBin - 1)
                val peak = max(whitened[bInt - 1], max(whitened[bInt], whitened[bInt + 1]))
                if (h == 1 && magSpectrum[bInt] > rawMax) rawMax = magSpectrum[bInt]
                val w = harmonicWeights[h - 1]
                s += peak * w
                if (peak > 0.025f) presentHarmonics++
            }
            val harmonicBonus = if (presentHarmonics >= 2) {
                1.0f + min(presentHarmonics - 1, 3) * 0.13f
            } else {
                0.70f
            }
            val regW = if (allowLowSoloBass && i < 16) {
                max(melodyRegisterWeights[i], 0.90f)
            } else {
                melodyRegisterWeights[i]
            }
            val valSal = s * harmonicBonus * regW
            salience[i] = valSal
            sumSalience += valSal
        }

        val work = salience.clone()
        val polyHz = FloatArray(MAX_POLY_PEAKS)
        val polySal = FloatArray(MAX_POLY_PEAKS)
        var polyCount = 0

        var firstPeak = 0f
        for (slot in 0 until MAX_POLY_PEAKS) {
            var bestIdx = -1
            var bestVal = 0f
            for (i in 0 until SEMITONE_COUNT) {
                val v = work[i]
                if (v > bestVal) {
                    val left = if (i > 0) work[i - 1] else 0f
                    val right = if (i < SEMITONE_COUNT - 1) work[i + 1] else 0f
                    if (v >= left && v >= right) {
                        bestVal = v
                        bestIdx = i
                    }
                }
            }
            // Ambang lebih rendah agar intro piano / flute / gitar lembut tidak hilang!
            if (bestIdx < 0 || bestVal < 0.045f) break
            if (slot == 0) {
                firstPeak = bestVal
            } else if (bestVal < firstPeak * 0.46f) {
                break
            }

            var refinedIdx = bestIdx.toFloat()
            if (bestIdx in 1 until (SEMITONE_COUNT - 1)) {
                val y1 = salience[bestIdx - 1]
                val y2 = salience[bestIdx]
                val y3 = salience[bestIdx + 1]
                val d = y1 - 2f * y2 + y3
                if (abs(d) > 1e-6f) {
                    refinedIdx += (0.5f * (y1 - y3) / d).coerceIn(-0.48f, 0.48f)
                }
            }
            val hz = (440.0 * 2.0.pow((BASE_MIDI + refinedIdx - 69.0) / 12.0)).toFloat()
            polyHz[polyCount] = hz
            polySal[polyCount] = bestVal
            polyCount++

            for (delta in -2..2) {
                val ni = bestIdx + delta
                if (ni in 0 until SEMITONE_COUNT) work[ni] *= 0.08f
            }
            val harmonicOffsets = intArrayOf(12, 19, 24, 28, -12)
            for (off in harmonicOffsets) {
                val hi = bestIdx + off
                if (hi in 0 until SEMITONE_COUNT) {
                    work[hi] *= if (off > 0) 0.22f else 0.32f
                }
            }
        }

        // Pilih suara melodi utama: jika polifonik, beri bonus lembut ke suara atas kecuali bass solo
        var topPitchHz = if (polyCount > 0) polyHz[0] else 0f
        if (polyCount >= 2 && !allowLowSoloBass) {
            var bestMelodyScore = -1f
            for (k in 0 until polyCount) {
                val midi = hzToMidi(polyHz[k])
                val relSal = polySal[k] / firstPeak.coerceAtLeast(1e-5f)
                val voiceHeightBonus = ((midi - 50f) / 38f).coerceIn(0f, 1f) * 0.24f
                val score = relSal + voiceHeightBonus
                if (score > bestMelodyScore && relSal >= 0.58f) {
                    bestMelodyScore = score
                    topPitchHz = polyHz[k]
                }
            }
        }

        val meanSal = sumSalience / SEMITONE_COUNT
        val sharpness = if (meanSal > 1e-5f) (firstPeak / meanSal) else 0f
        val conf = (((sharpness - 1.28f) / 3.4f) * (1f - spectralFlatness * 0.42f)).coerceIn(0f, 1f)

        val secondSal = if (polyCount >= 2) polySal[1] else 0f
        val topVoiceDominance = if (firstPeak > 1e-5f) {
            (1f - (secondSal / firstPeak) * 0.65f).coerceIn(0f, 1f)
        } else 0f

        val isChordLike = polyCount >= 2 && secondSal >= firstPeak * 0.60f && spectralFlatness < 0.64f

        return PolyExtraction(
            salienceBins = salience,
            polyPitchesHz = polyHz,
            polySaliences = polySal,
            polyCount = polyCount,
            topPitchHz = topPitchHz,
            confidence = conf,
            isChordLike = isChordLike,
            topVoiceDominance = topVoiceDominance,
            rawPeakEnergy = rawMax,
        )
    }

    /**
     * Soft HPSS (Harmonic-Percussive Separation) pada matriks 22 pita agregat sepanjang waktu.
     * Menjaga kurva serangan tetap kausal (bebas pre-echo!) sambil mengukur stabilitas tonal.
     */
    fun computeHpssScores(frames: List<SpectralFrame>): Array<HpssFrameScores> {
        val n = frames.size
        val out = Array(n) { HpssFrameScores(0.5f, 0.5f, 0f, 0f, 0f, 0f) }
        if (n < 5) return out

        val bandCount = 22
        val matrix = Array(n) { i ->
            val src = frames[i].semitoneBins
            FloatArray(bandCount) { b ->
                val idx = (b * 3).coerceAtMost(SEMITONE_COUNT - 1)
                var m = src[idx]
                if (idx + 1 < SEMITONE_COUNT) m = max(m, src[idx + 1])
                if (idx + 2 < SEMITONE_COUNT) m = max(m, src[idx + 2])
                m
            }
        }

        val halfTime = 4
        val halfFreq = 2
        val tBuf = FloatArray(halfTime * 2 + 1)
        val fBuf = FloatArray(halfFreq * 2 + 1)

        var prevHarmSum = 0f
        for (i in 0 until n) {
            val f = frames[i]
            val row = matrix[i]
            var harmSum = 0f
            var percSum = 0f

            for (b in 0 until bandCount) {
                var tc = 0
                val tStart = max(0, i - halfTime)
                val tEnd = min(n - 1, i + halfTime)
                for (ti in tStart..tEnd) tBuf[tc++] = matrix[ti][b]
                val hVal = medianOf(tBuf, tc)

                var fc = 0
                val fStart = max(0, b - halfFreq)
                val fEnd = min(bandCount - 1, b + halfFreq)
                for (fi in fStart..fEnd) fBuf[fc++] = row[fi]
                val pVal = medianOf(fBuf, fc)

                val h2 = hVal * hVal
                val p2 = pVal * pVal
                val denom = h2 + p2 + 1e-6f
                harmSum += row[b] * (h2 / denom)
                percSum += row[b] * (p2 / denom)
            }

            val totalHP = (harmSum + percSum).coerceAtLeast(1e-5f)
            val hRatioRaw = (harmSum / totalHP).coerceIn(0f, 1f)
            val pRatioRaw = (percSum / totalHP).coerceIn(0f, 1f)

            // Cek stabilitas tonal tepat sesudah serangan (bebas pre-echo)
            var ringEnergy = 0f
            var ringConf = 0f
            var ringFrames = 0
            val lookEnd = min(n - 1, i + 3)
            for (k in (i + 1)..lookEnd) {
                val fk = frames[k]
                ringEnergy += (fk.melodyBandEnergy + fk.lowMidEnergy * 0.45f) * (1f - fk.spectralFlatness)
                ringConf += fk.pitchConfidence
                ringFrames++
            }
            val avgRing = if (ringFrames > 0) ringEnergy / ringFrames else 0f
            val avgRingConf = if (ringFrames > 0) ringConf / ringFrames else f.pitchConfidence
            val baseRef = max(
                f.melodyBandEnergy + f.lowMidEnergy * 0.45f,
                (frames[min(n - 1, i + 1)].melodyBandEnergy + frames[min(n - 1, i + 1)].lowMidEnergy * 0.45f) * 0.85f
            )
            val ringPersistence = if (baseRef > 1e-4f) (avgRing / baseRef).coerceIn(0f, 1.0f) else 0f

            val tonality = (1f - f.spectralFlatness).coerceIn(0f, 1f)
            val melodyVsSub = (f.melodyBandEnergy / (f.melodyBandEnergy + f.subBassEnergy * 0.68f + 1e-4f))
            val melodyVsAir = (f.melodyBandEnergy / (f.melodyBandEnergy + f.highAirEnergy * 1.35f + 1e-4f))

            // Beri bobot seimbang pada harmonik, tonalitas, & pitchConfidence agar gitar/vokal/piano
            // dalam rekaman full-band (flatness 0.40..0.58) tetap dikenali sebagai melodi!
            val melodyChar = (
                hRatioRaw * 0.28f +
                    tonality * 0.22f +
                    f.tonalPeakRatio * 0.14f +
                    max(f.pitchConfidence, avgRingConf) * 0.26f +
                    (melodyVsSub * melodyVsAir) * 0.10f
                ).coerceIn(0f, 1f)

            val harmonicRise = max(0f, harmSum - prevHarmSum)
            prevHarmSum = harmSum * 0.72f + prevHarmSum * 0.28f

            val rawAttack = f.melodyFlux * 0.56f + f.salienceFlux * 0.92f + harmonicRise * 0.12f
            val melodyAct = rawAttack *
                (0.40f + melodyChar * 0.92f) *
                (0.68f + ringPersistence * 0.32f)

            val drumChar = (
                pRatioRaw * 0.35f +
                    f.spectralFlatness * 0.30f +
                    (1f - melodyVsSub) * 0.23f +
                    (1f - f.pitchConfidence) * 0.12f
                ).coerceIn(0f, 1f)
            val drumAct = f.drumFlux * (0.40f + drumChar * 0.90f)

            out[i] = HpssFrameScores(
                harmonicRatio = melodyChar,
                percussiveRatio = drumChar,
                melodyActivation = melodyAct,
                drumActivation = drumAct,
                harmonicEnergy = harmSum,
                tonalStability = (ringPersistence * 0.55f + avgRingConf * 0.45f).coerceIn(0f, 1f),
            )
        }
        return out
    }

    /**
     * Pelacakan kontur melodi dua-tahap:
     * 1) Forward continuity scoring (memilih kandidat polifonik paling mulus secara musikal).
     * 2) Bridge celah pendek (<= 2 frame) agar melodi yang terkena pukulan drum singkat tidak terputus.
     */
    fun trackMelodyContour(frames: List<SpectralFrame>): FloatArray {
        val n = frames.size
        val contour = FloatArray(n)
        var prevHz = 0f
        var silentFrames = 0

        for (i in 0 until n) {
            val f = frames[i]
            if (f.polyCount == 0 || f.primaryPitchHz <= 0f || f.pitchConfidence < 0.18f) {
                contour[i] = 0f
                silentFrames++
                if (silentFrames > 10) prevHz = 0f
                continue
            }
            silentFrames = 0

            if (prevHz <= 0f || f.polyCount == 1) {
                contour[i] = f.primaryPitchHz
                prevHz = f.primaryPitchHz
                continue
            }

            var bestHz = f.primaryPitchHz
            var bestScore = Float.NEGATIVE_INFINITY
            val maxSal = f.polySaliences[0].coerceAtLeast(1e-5f)
            val prevMidi = hzToMidi(prevHz)

            for (k in 0 until f.polyCount) {
                val candHz = f.polyPitchesHz[k]
                if (candHz <= 0f) continue
                val relSal = f.polySaliences[k] / maxSal
                val candMidi = hzToMidi(candHz)
                val semitoneJump = abs(candMidi - prevMidi)
                val continuity = exp(-(semitoneJump / 10.0f).toDouble()).toFloat() * 0.46f
                val voiceBonus = ((candMidi - 50f) / 38f).coerceIn(0f, 1f) * 0.22f
                val score = relSal + continuity + voiceBonus
                if (score > bestScore) {
                    bestScore = score
                    bestHz = candHz
                }
            }
            contour[i] = bestHz
            prevHz = bestHz
        }

        // Tahap 2: Jembatani dropout 1–2 frame (mis. saat kick/snare singkat menutupi nada berkelanjutan)
        var i = 1
        while (i < n - 2) {
            if (contour[i] == 0f && contour[i - 1] > 0f) {
                val lookNext = when {
                    contour[i + 1] > 0f -> i + 1
                    contour[i + 2] > 0f -> i + 2
                    else -> -1
                }
                if (lookNext > i) {
                    val mPrev = hzToMidi(contour[i - 1])
                    val mNext = hzToMidi(contour[lookNext])
                    if (abs(mNext - mPrev) <= 2.5f && frames[i].rms >= frames[i - 1].rms * 0.35f) {
                        for (k in i until lookNext) {
                            contour[k] = contour[i - 1]
                        }
                    }
                }
            }
            i++
        }
        return contour
    }

    /**
     * Mengukur durasi sustain nyata nada melodi (menggunakan korelasi kosinus pada bank semitone
     * & toleransi vibrato ~2.3 semitone + baseline energi lokal agar bagian intro/interlude tetap akurat!).
     */
    fun estimateMelodySustainMs(
        frames: List<SpectralFrame>,
        hpss: Array<HpssFrameScores>,
        contourHz: FloatArray,
        startIdx: Int,
        hopMs: Float,
        localRefEnergy: Float,
    ): Long {
        val base = frames[startIdx]
        val baseEnergy = max(base.melodyBandEnergy, base.lowMidEnergy * 0.9f)
        if (baseEnergy < localRefEnergy * 0.14f) return 0L

        val refIdx = min(frames.size - 1, startIdx + 1)
        val refBins = frames[refIdx].semitoneBins
        var refNormSq = 0f
        for (v in refBins) refNormSq += v * v
        if (refNormSq < 1e-6f) return 0L
        val refNorm = sqrt(refNormSq)

        val refPitch = contourHz[refIdx].takeIf { it > 0f } ?: base.primaryPitchHz
        val energyFloor = baseEnergy * 0.28f
        val maxLookAhead = min(frames.size - 1, startIdx + (2100f / hopMs).toInt())
        var idx = startIdx + 2
        var consecutiveDrop = 0

        while (idx <= maxLookAhead) {
            val cur = frames[idx]
            val curBins = cur.semitoneBins

            var dot = 0f
            var curNormSq = 0f
            for (b in 0 until SEMITONE_COUNT) {
                dot += refBins[b] * curBins[b]
                curNormSq += curBins[b] * curBins[b]
            }
            val sim = if (curNormSq > 1e-6f) dot / (refNorm * sqrt(curNormSq)) else 0f

            val isNewNote = idx > startIdx + 5 &&
                hpss[idx].melodyActivation > hpss[startIdx].melodyActivation * 0.74f &&
                (cur.melodyFlux > base.melodyFlux * 0.68f || cur.salienceFlux > base.salienceFlux * 0.78f)
            if (isNewNote) break

            val curPitch = contourHz[idx].takeIf { it > 0f } ?: cur.primaryPitchHz
            val pitchChanged = refPitch > 0f && curPitch > 0f &&
                cur.pitchConfidence >= 0.44f &&
                abs(ln(curPitch / refPitch)) > 0.145f // > ~2.5 semitone

            val curEnergy = max(cur.melodyBandEnergy, cur.lowMidEnergy * 0.9f)
            if (curEnergy < energyFloor || sim < 0.50f || pitchChanged) {
                consecutiveDrop++
                if (consecutiveDrop >= 3) break
            } else {
                consecutiveDrop = 0
            }
            idx++
        }

        val lengthMs = (((idx - consecutiveDrop) - startIdx) * hopMs).toLong()
        return if (lengthMs >= 280L) lengthMs.coerceAtMost(2200L) else 0L
    }

    fun pitchHzToNorm(hz: Float): Float {
        if (hz <= 0f) return 0.5f
        val midi = hzToMidi(hz)
        return ((midi - 38f) / 62f).coerceIn(0f, 1f)
    }

    fun hzToMidi(hz: Float): Float {
        if (hz <= 0f) return 60f
        return (69.0 + 12.0 * (ln(hz / 440.0) / ln(2.0))).toFloat()
    }

    private val NOTE_NAMES = arrayOf("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

    fun hzToNoteName(hz: Float): String {
        if (hz <= 20f) return "—"
        val midi = kotlin.math.round(hzToMidi(hz)).toInt().coerceIn(12, 127)
        val note = NOTE_NAMES[((midi % 12) + 12) % 12]
        val octave = (midi / 12) - 1
        return "$note$octave"
    }

    private fun medianOf(arr: FloatArray, count: Int): Float {
        if (count <= 0) return 0f
        if (count == 1) return arr[0]
        for (i in 1 until count) {
            val key = arr[i]
            var j = i - 1
            while (j >= 0 && arr[j] > key) {
                arr[j + 1] = arr[j]
                j--
            }
            arr[j + 1] = key
        }
        return arr[count / 2]
    }
}
