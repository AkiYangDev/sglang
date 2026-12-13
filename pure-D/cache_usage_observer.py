"""Metadata-only usage retention, no clocks/transport/content changes."""
def retain_cache_usage(chunk,output):
 usage=chunk.get('usage')
 if not isinstance(usage,dict):return
 old=output.extra_details_data.get('prefix_cache_usage',{});value={'usage_events':old.get('usage_events',0)+1,'AIS_time_points_unchanged':True}
 p,c=usage.get('prompt_tokens'),usage.get('completion_tokens')
 details=usage.get('prompt_tokens_details');cached=details.get('cached_tokens') if isinstance(details,dict) else None
 if any(type(v) is not int or v<0 for v in (p,c)):
  value['status']='INVALID_NUMERIC_USAGE'
 else:
  value.update(prompt_tokens=p,completion_tokens=c)
  if type(cached) is int and 0<=cached<=p:value.update(status='OBSERVED',cached_tokens=cached)
  else:value.update(status='CACHED_TOKENS_NOT_OBSERVED',cached_tokens='NOT_OBSERVED')
 output.extra_details_data['prefix_cache_usage']=value
