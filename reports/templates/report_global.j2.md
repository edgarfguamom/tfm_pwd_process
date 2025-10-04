# Informe Global

## Resumen
[[LOCK: Registros analizados: {{ f("glob/records_total") }} [glob/records_total]]]
[[LOCK: Longitud media: {{ f("glob/length_mean_all") }} [glob/length_mean_all]]]
[[LOCK: Cobertura Markov@100 (test): {{ pct("glob/coverage_mass_at_100_test") }} [glob/coverage_mass_at_100_test]]]

{{ section_llm("resumen") }}

## Patrones principales
[[LOCK: % con sufijo numérico: {{ pct("glob/with_digit_suffix_all") }} [glob/with_digit_suffix_all]]]
[[LOCK: % con año: {{ pct("glob/with_year_all") }} [glob/with_year_all]]]
[[LOCK: Top plantillas (global): {{ list_templates("glob/top_templates", 5) }} [glob/top_templates]]]

{{ section_llm("patrones") }}

## Cobertura (Markov/PCFG)
[[LOCK: @10: {{ pct("glob/coverage_mass_at_10_test") }} [glob/coverage_mass_at_10_test]]]
[[LOCK: @100: {{ pct("glob/coverage_mass_at_100_test") }} [glob/coverage_mass_at_100_test]]]
[[LOCK: @1000: {{ pct("glob/coverage_mass_at_1000_test") }} [glob/coverage_mass_at_1000_test]]]

{{ section_llm("cobertura") }}

## Políticas (visión global)
[[LOCK: % dominios afectados por política base: {{ pct("glob/policy_affected_rate") if f_exists("glob/policy_affected_rate") else "Dato no disponible [MISSING]" }} [glob/policy_affected_rate]]]

{{ section_llm("politicas") }}

## Recomendaciones RR. HH. (resumen)
- Refuerza longitud mínima y evita patrones previsibles.
- Prioriza educación y rotación segura de credenciales.
- Monitoriza dominios con mayor exposición.

{{ section_llm("rrhh") }}

