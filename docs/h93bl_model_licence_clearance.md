# H9.3b-L: Whisper large-v3 model licence and provenance clearance

Status: research and documentation only. No weights were downloaded, converted or loaded, and no inference was run. This is a technical and licensing assessment for planning. It is **not legal advice**. Written confirmation from the publisher or qualified counsel is recommended before commercial distribution.

Sources were read on **2026-11-21**. Each source is cited with its URL. Where a source was not read directly, this is stated.

## A. Executive summary

- Both candidate weight sets are published under **permissive licences**: MIT in the publisher's own README, and Apache-2.0 in the original model's Hugging Face metadata. The Systran conversion is tagged MIT.
- **No restrictive licence term was found** for commercial use, internal use, conversion, output use or redistribution. The earlier hold was based on the lack of a licence file and on the conflicting tags. Neither point restricts commercial use.
- The **publisher's own statement** is the strongest evidence: the OpenAI Whisper repository says "Whisper's code and model weights are released under the MIT License." That sentence is in the README. The LICENSE file itself names only "the Software".
- The **metadata conflict** is real: the same original weights are tagged MIT on GitHub and Apache-2.0 on Hugging Face. Both licences permit commercial use, so the conflict changes the attribution duties rather than the permission.
- **Recommended path: A**, use the original OpenAI weights and convert them ourselves, with notices that satisfy both licences. The conversion record must be kept (section H).
- **Gate:** the hold on download and conversion can be lifted once you accept this document. Written confirmation remains recommended before offering a commercial SaaS or distributing weights to customers (section G).

## B. Exact repositories and revisions

| Item | Original weights (OpenAI) | Converted weights (Systran) |
|---|---|---|
| Repository | `openai/whisper-large-v3` (Hugging Face) | `Systran/faster-whisper-large-v3` (Hugging Face) |
| Revision (pinned) | `06f233fe06e710322aca913c1bc4249a0d71fce1` ("Update README.md", 2024-08-12) | `edaa852ec7e145841d8ffdb056a99866b5f0a478` |
| Declared description | Original model | "This repository contains the conversion of openai/whisper-large-v3 to the CTranslate2 model format." |
| Format | safetensors (fp16 and fp32 shards), PyTorch `.bin`, Flax `.msgpack` | CTranslate2 `model.bin` (fp16), tokenizer, config |
| Size | 24.7 GB total repository | 3.09 GB |

Source code for the original model is the `openai/whisper` GitHub repository, `main` branch. Its LICENSE is MIT and its model card is `model-card.md` on the same branch. The GitHub `main` revision was read on the date above; a commit-level pin for the code repository was not recorded and should be added before any release.

## C. Source evidence

| # | Source | What it states | Verified? |
|---|---|---|---|
| S1 | https://github.com/openai/whisper/blob/main/README.md ("License" section) | "Whisper's code and model weights are released under the MIT License. See LICENSE for further details." | Read directly |
| S2 | https://github.com/openai/whisper/blob/main/LICENSE | "MIT License", "Copyright (c) 2022 OpenAI". The licence text grants rights in "the Software" and does not mention model weights. | Read directly |
| S3 | https://github.com/openai/whisper/tree/main | Top-level files include LICENSE and model-card.md. No NOTICE, ATTRIBUTION or separate weights-licence file. | Read directly |
| S4 | https://github.com/openai/whisper/blob/main/model-card.md | Contains no licence statement. Intended-use guidance: "we caution against using Whisper models to transcribe recordings of individuals taken without their consent"; "We recommend against use in high-risk domains like decision-making contexts". | Read directly |
| S5 | https://huggingface.co/openai/whisper-large-v3/blob/06f233fe06e710322aca913c1bc4249a0d71fce1/README.md | YAML front matter `license: apache-2.0`; header "License: apache-2.0". No licence text in the body. | Read directly |
| S6 | https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1 | No LICENSE, NOTICE or licence-named file. | Read directly |
| S7 | https://huggingface.co/Systran/faster-whisper-large-v3/blob/edaa852ec7e145841d8ffdb056a99866b5f0a478/README.md | YAML `license: mit`; header "License: mit". The body names OpenAI's model only as the source of the conversion, and states no licence for it. | Read directly |
| S8 | https://huggingface.co/Systran/faster-whisper-large-v3/tree/edaa852ec7e145841d8ffdb056a99866b5f0a478 | Files: `.gitattributes`, `README.md`, `config.json`, `model.bin`, `preprocessor_config.json`, `tokenizer.json`, `vocabulary.json`. No LICENSE or NOTICE. | Read directly |
| S9 | https://www.apache.org/licenses/LICENSE-2.0.txt | Full Apache-2.0 text (sections 2, 3, 4, 6 used below). | Read directly |
| S10 | https://opensource.org/license/mit | MIT permission grant and notice requirement. | Read directly |
| S11 | https://github.com/OpenNMT/CTranslate2/blob/master/LICENSE | MIT, "Copyright (c) 2018- SYSTRAN" and "Copyright (c) 2019- The OpenNMT Authors". | Read in earlier session (H9.3b-0) |
| S12 | https://github.com/SYSTRAN/faster-whisper | MIT licence stated on the repository page. | Read in earlier session |

Note on the metadata: S5 and S7 are repository metadata fields. The Hugging Face metadata is not itself a licence grant, and neither repository contains a licence file at the pinned revision.

## D. Licence comparison: the two candidates

| Question | OpenAI original weights | Systran converted weights |
|---|---|---|
| Declared licence (metadata) | Apache-2.0 (S5) | MIT (S7) |
| Declared licence (publisher statement) | MIT, "model weights" (S1) | Not stated; refers to OpenAI's model card |
| Licence file at pinned revision | None (S6) | None (S8) |
| Licence text in model card | None (S5) | None (S7) |
| Does a licence explicitly cover the weights? | Yes, per S1 (README). Not per S2 (LICENSE text, which says "the Software"). | Only through the MIT tag (S7). The body makes no weights statement. |
| Conflict between sources | Yes: S1 says MIT, S5 says Apache-2.0 for the same weights | Yes: Systran says MIT for a conversion of weights that OpenAI declares under Apache-2.0 (S5) or MIT (S1) |

## E. Verified legal terms (quoted)

**Apache License 2.0** (S9):
- Section 4 conditions: "provided that You meet the following conditions". Recipients must receive a copy of the License (4(a)); modified files must carry "prominent notices stating that You changed the files" (4(b)); the notices must be retained "all copyright, patent, trademark, and attribution notices from the Source form of the Work" (4(c)).
- NOTICE file: a readable copy of NOTICE attribution must be included **only if the Work includes a NOTICE file** (4(d)). The repository contains none, so this duty does not currently arise.
- Patent grant (section 3): a "perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable" patent licence, which terminates if the licensee starts patent litigation alleging the Work infringes.
- Trademarks (section 6): "This License does not grant permission to use the trade names, trademarks, service marks, or product names of the Licensor."
- Commercial use: section 2 grants a "perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable copyright license" to reproduce, prepare derivative works, distribute and sublicense. The text does not use the words "commercial use", but commercial use is within the grant.

**MIT License** (S10):
- Permission: "free of charge, to any person obtaining a copy of this software … to deal in the Software without restriction", including use, copy, modify, merge, publish, distribute, sublicense and sell.
- Condition: "The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software."
- The MIT notice requirement does not require a NOTICE file or a statement of changes.

## F. Commercial-use position, by use case

Classifications: **Clearly permitted** (by verified terms); **Permitted subject to conditions**; **Unclear, requires written confirmation**; **Not permitted**.

| Use case | Classification | Basis and conditions |
|---|---|---|
| 1. Internal transcription (our own processing) | **Permitted subject to conditions** | Under either licence, internal use requires no distribution. Keep the copyright and licence notices with the converted files and the application's documentation. |
| 2. Commercial SaaS offering transcription (users upload recordings, we return transcripts) | **Permitted subject to conditions**; written confirmation recommended | Both licences permit commercial use and do not restrict the outputs. The SaaS model does not distribute the weights. The conditions are the notices in section H. The metadata conflict is the reason for the recommended confirmation. |
| 3. Generated derived transcripts and timestamps | **Permitted** (no restriction found in either licence) | Neither licence restricts outputs. That transcripts are not derivative works of the weights is an **interpretation**, not a stated term; it is consistent with ordinary usage and does not need confirmation for internal or SaaS use. |
| 4. Converting the original weights to CTranslate2 format | **Permitted subject to conditions** | Apache-2.0 section 4(b) requires prominent notices that the files were changed. MIT permits modification with the notice retained. The conversion record in section H supplies that information. |
| 5. Distributing the application, keeping weights separate and downloaded at install | **Permitted subject to conditions** | If the application distributes the weights, use case 6 applies. |
| 6. Distributing the weights to customers | **Permitted subject to conditions**; written confirmation required | Requires a copy of the licence (Apache 4(a); MIT notice), retention of notices, change notices for the conversion, and the NOTICE copy only if one exists. Which licence governs the distributed file is the unresolved point. |
| 7. Relicensing the converted weights under a proprietary licence | **Unclear, requires written confirmation** | Apache-2.0 requires the original weights to remain under Apache-2.0 terms; a derivative may carry its own terms only for its own additions. MIT permits sublicensing of the whole. Which applies depends on the metadata conflict and must not be asserted without confirmation. |
| 8. Use of the OpenAI or Systran names or marks in product names or marketing | **Not permitted without permission** | Apache-2.0 section 6 excludes trademark rights. The model card's own warnings also apply (section I). |

## F2. Systran converted weights: additional position

- The Systran repository gives MIT as the declared licence for a conversion of OpenAI's weights (S7). A converter cannot grant rights in the original weights that the original licensor did not grant. The MIT tag is therefore relevant only to the conversion, and the original rights apply to the underlying weights.
- The Systran conversion would give us a provenance chain controlled by a third party, with no separate statement about the weights. For that reason, path A is preferred.

## G. Remaining uncertainties

1. **Which licence governs the original weights.** The publisher's README says MIT for "code and model weights"; the Hugging Face metadata says Apache-2.0. Both are permissive, so the outcome for commercial use is the same, but the attribution duties differ. A single written statement from OpenAI would resolve this.
2. **Whether the README's weights statement is effective.** S2 names only "the Software" in its licence text. The README sentence is a publisher statement, and whether it extends the licence grant has not been confirmed by a licence instrument.
3. **Conversion terms.** No statement from either publisher addresses format conversion as such. Both licences permit modification, so this is an interpretation, not a verified term.
4. **Model-card use restrictions.** S4 contains usage cautions and recommendations, not licence conditions. They are not binding on us as licence terms, but they bear on product policy, particularly the consent warning for transcribing recordings of individuals.
5. **Applicable jurisdiction.** The assessment above does not consider data-protection law, which is handled separately under the consent and biometric review (H9.3b-E).
6. **Systran's rights.** Whether Systran holds any rights in the conversion beyond the original licence has not been confirmed.

## H. Provenance and attribution requirements (for any use)

Keep, for every converted artefact:
- Source repository and immutable revision (`06f233fe06e710322aca913c1bc4249a0d71fce1`), with its file SHA-256 values.
- Conversion tool and version (`ctranslate2` 4.9.0, MIT, from S11) and the exact command and flags used.
- Output file SHA-256 values, date and operator.
- A statement of changes: format conversion to CTranslate2 and storage in float16. Record the operation exactly; do not describe it as quantisation unless precision changes are verified.

Attribution to include with any distribution, and recommended in the application's documentation:
- The MIT notice: "Copyright (c) 2022 OpenAI. Permission is hereby granted, free of charge… The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software."
- A copy of the Apache License 2.0 (section 4(a)), because the Hugging Face metadata names it.
- A statement that the files were converted from the OpenAI model at the revision above.

Dual-licence attribution is the conservative choice, because it satisfies both declared licences without choosing between them.

## I. Model-card use policy (for the product)

The OpenAI model card (S4) recommends against:
- transcribing recordings of individuals taken without their consent;
- use in high-risk domains such as decision-making contexts.

These are not licence terms. They are consistent with the consent-first recruitment plan in H9.3b-E, and the product should enforce them through its consent process.

## J. Options

| Option | Description | Assessment |
|---|---|---|
| **A** | Use the original OpenAI weights and convert them ourselves | **Recommended.** Clearest provenance chain. Both declared licences are permissive, and dual-licence attribution satisfies both. |
| B | Use the Systran converted weights | Technically equivalent, but the provenance is controlled by a third party and the weights statement is absent. Acceptable as a reference, not as the primary source. |
| C | Another Whisper-compatible model | Not necessary on current evidence, because the licences found are permissive. Reconsider only if written confirmation for OpenAI is refused. |
| D | Written clarification or legal review before proceeding | Recommended before a commercial SaaS launch or any distribution of weights. Not required for internal evaluation and conversion, given the permissive terms. |

## K. Recommended decision

1. Accept option A for internal evaluation, conversion and testing on the pinned revision `06f233fe…`.
2. Keep the notices in section H with every converted artefact from the outset.
3. Before a commercial SaaS launch or any distribution of weights: obtain written confirmation from OpenAI, or counsel's opinion, on the governing licence (section G1) and the conversion point (G3).
4. Do not use the OpenAI or Systran names in product branding (section F, use case 8).

## L. Approval gate for the next phase

The next phase (model download, conversion and inference, H9.3b-4 and after) requires your separate authorisation. Before it can begin, please confirm:
- That you accept option A and the dual-licence attribution in section H.
- That internal evaluation, conversion and testing may proceed under the conditions above, while the commercial-distribution confirmation remains outstanding.
- The download destination `C:\AI\asr-models\` and the manifest requirements from H9.3b-3.

Until then, no weights are downloaded, converted or loaded.
