# Informe por Dominio: {{ domain }}

## Resumen
[[LOCK: Longitud mediana: {{ f("dom:%s/length_median_all"|format(domain)) }} [dom:{{domain}}/length_median_all]]]
[[LOCK: p95 de longitud: {{ f("dom:%s/length_p95_all"|format(domain)) }} [dom:{{domain}}/length_p95_all]]]

{{ section_llm("resumen", domain=domain) }}

## Patrones
[[LOCK: % con sufijo numérico: {{ pct("dom:%s/with_digit_suffix_all"|format(domain)) }} [dom:{{domain}}/with_digit_suffix_all]]]
[[LOCK: % con año: {{ pct("dom:%s/with_year_all"|format(domain)) }} [dom:{{domain}}/with_year_all]]]
[[LOCK: Top plantillas: {{ list_templates("dom:%s/top_templates"|format(domain), 5) }} [dom:{{domain}}/top_templates]]]

{{ section_llm("patrones", domain=domain) }}

## Cobertura (Markov/PCFG)
[[LOCK: @10: {{ pct("dom:%s/coverage_mass_at_10_test"|format(domain)) }} [dom:{{domain}}/coverage_mass_at_10_test]]]
[[LOCK: @100: {{ pct("dom:%s/coverage_mass_at_100_test"|format(domain)) }} [dom:{{domain}}/coverage_mass_at_100_test]]]
[[LOCK: @1000: {{ pct("dom:%s/coverage_mass_at_1000_test"|format(domain)) }} [dom:{{domain}}/coverage_mass_at_1000_test]]]

{{ section_llm("cobertura", domain=domain) }}

## Políticas (impacto local)
[[LOCK: % cuentas afectadas (política base): {{ pct("dom:%s/policy_affected_rate"|format(domain)) if f_exists("dom:%s/policy_affected_rate"|format(domain)) else "Dato no disponible [MISSING]" }} [dom:{{domain}}/policy_affected_rate]]]

{{ section_llm("politicas", domain=domain) }}

## Recomendaciones RR. HH.
- Endurecer política de longitud y evitar años/sufijos largos.
- Campañas de sensibilización con ejemplos reales del dominio.
- Revisiones periódicas de exposición y rotación.

{{ section_llm("rrhh", domain=domain) }}

