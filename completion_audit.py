from run import app

print("\nREGISTERED FLASK ROUTES:")
for rule in sorted(app.url_map.iter_rules(), key=lambda r: r.rule):
    print(f"{','.join(sorted(rule.methods - {'HEAD', 'OPTIONS'})):15} {rule.rule}")
